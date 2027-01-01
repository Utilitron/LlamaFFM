package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import static java.lang.foreign.ValueLayout.*;

/**
 * A {@link VideoDecoder} as llama.cpp's {@code mtmd_helper_video_decoder}. The native functions are made once; each
 * decoder and each open video is found by a number that llama.cpp passes back as its pointer
 */
final class NativeVideoDecoder implements AutoCloseable {
    
    private static final Map<Long, VideoDecoder> DECODERS = new ConcurrentHashMap<>();
    private static final Map<Long, State> VIDEOS = new ConcurrentHashMap<>();
    private static final AtomicLong IDS = new AtomicLong(1);
    private static final MemorySegment OPEN, START, READ_FRAME, READ_AUDIO, CLOSE;
    
    static {
        try {
            Linker linker = Linker.nativeLinker();
            var lookup = MethodHandles.lookup();
            Arena global = Arena.global();
            OPEN = linker.upcallStub(lookup.findStatic(NativeVideoDecoder.class, "open",
                            MethodType.methodType(MemorySegment.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, long.class, MemorySegment.class)),
                    FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS), global);
            START = linker.upcallStub(lookup.findStatic(NativeVideoDecoder.class, "start",
                            MethodType.methodType(boolean.class, MemorySegment.class, int.class, int.class, float.class, MemorySegment.class)),
                    FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_INT, JAVA_INT, JAVA_FLOAT, ADDRESS), global);
            READ_FRAME = linker.upcallStub(lookup.findStatic(NativeVideoDecoder.class, "readFrame",
                            MethodType.methodType(boolean.class, MemorySegment.class, MemorySegment.class, int.class, int.class)),
                    FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT), global);
            READ_AUDIO = linker.upcallStub(lookup.findStatic(NativeVideoDecoder.class, "readAudio",
                            MethodType.methodType(MemorySegment.class, MemorySegment.class, int.class, MemorySegment.class)),
                    FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT, ADDRESS), global);
            CLOSE = linker.upcallStub(lookup.findStatic(NativeVideoDecoder.class, "close",
                            MethodType.methodType(void.class, MemorySegment.class)),
                    FunctionDescriptor.ofVoid(ADDRESS), global);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }
    
    /** An open video, with the memory of its last soundtrack */
    private static final class State {
        final VideoDecoder.Video video;
        Arena audio;
        byte[] frame = new byte[0];
        
        State(VideoDecoder.Video video) {
            this.video = video;
        }
    }
    
    private final long id;
    private final Arena arena = Arena.ofShared();
    private final MemorySegment struct;
    
    NativeVideoDecoder(VideoDecoder decoder) {
        id = IDS.getAndIncrement();
        DECODERS.put(id, decoder);
        struct = arena.allocate(MtmdBindings.VIDEO_DECODER_STRUCT);
        struct.set(ADDRESS, 0, OPEN);
        struct.set(ADDRESS, 8, START);
        struct.set(ADDRESS, 16, READ_FRAME);
        struct.set(ADDRESS, 24, READ_AUDIO);
        struct.set(ADDRESS, 32, CLOSE);
        struct.set(ADDRESS, 40, MemorySegment.ofAddress(id));
    }
    
    /** The struct to put in the options; valid until this is closed */
    MemorySegment struct() {
        return struct;
    }
    
    @Override
    public void close() {
        DECODERS.remove(id);
        arena.close();
    }
    
    private static State state(MemorySegment pointer) {
        return VIDEOS.get(pointer.address());
    }
    
    private static MemorySegment open(MemorySegment userData, MemorySegment path, MemorySegment buf, long len, MemorySegment info) {
        try {
            VideoDecoder decoder = DECODERS.get(userData.address());
            if (decoder == null) return MemorySegment.NULL;
            byte[] file;
            if (!buf.equals(MemorySegment.NULL) && len > 0) {
                file = buf.reinterpret(len).toArray(JAVA_BYTE);
            } else if (!path.equals(MemorySegment.NULL)) {
                file = java.nio.file.Files.readAllBytes(java.nio.file.Path.of(path.reinterpret(Long.MAX_VALUE).getString(0)));
            } else {
                return MemorySegment.NULL;
            }
            VideoDecoder.Video video = decoder.open(file);
            if (video == null) return MemorySegment.NULL;
            MemorySegment out = info.reinterpret(MtmdBindings.VIDEO_STREAM_INFO.byteSize());
            out.set(JAVA_INT, 0, video.width());
            out.set(JAVA_INT, 4, video.height());
            out.set(JAVA_FLOAT, 8, video.fps());
            out.set(JAVA_INT, 12, video.frameCount());
            out.set(JAVA_FLOAT, 16, video.duration());
            out.set(JAVA_INT, 20, 0);
            out.set(JAVA_INT, 24, 0);
            long key = IDS.getAndIncrement();
            VIDEOS.put(key, new State(video));
            return MemorySegment.ofAddress(key);
        } catch (Throwable t) {
            return MemorySegment.NULL;
        }
    }
    
    private static boolean start(MemorySegment pointer, int width, int height, float fps, MemorySegment fpsPicked) {
        try {
            State state = state(pointer);
            if (state == null) return false;
            boolean picked = state.video.start(width, height, fps);
            if (!fpsPicked.equals(MemorySegment.NULL)) fpsPicked.reinterpret(1).set(JAVA_BOOLEAN, 0, picked);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }
    
    private static boolean readFrame(MemorySegment pointer, MemorySegment rgb, int width, int height) {
        try {
            State state = state(pointer);
            if (state == null) return false;
            if (rgb.equals(MemorySegment.NULL)) return state.video.readFrame(null, width, height);
            int size = width * height * 3;
            if (state.frame.length != size) state.frame = new byte[size];
            if (!state.video.readFrame(state.frame, width, height)) return false;
            MemorySegment.copy(state.frame, 0, rgb.reinterpret(size), JAVA_BYTE, 0, size);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }
    
    private static MemorySegment readAudio(MemorySegment pointer, int sampleRate, MemorySegment count) {
        try {
            State state = state(pointer);
            MemorySegment n = count.reinterpret(JAVA_LONG.byteSize());
            n.set(JAVA_LONG, 0, 0L);
            if (state == null) return MemorySegment.NULL;
            float[] samples = state.video.readAudio(sampleRate);
            if (state.audio != null) state.audio.close();
            state.audio = null;
            if (samples == null || samples.length == 0) return MemorySegment.NULL;
            state.audio = Arena.ofShared();
            MemorySegment data = state.audio.allocateFrom(JAVA_FLOAT, samples);
            n.set(JAVA_LONG, 0, (long) samples.length);
            return data;
        } catch (Throwable t) {
            return MemorySegment.NULL;
        }
    }
    
    private static void close(MemorySegment pointer) {
        State state = VIDEOS.remove(pointer.address());
        if (state == null) return;
        try {
            if (state.audio != null) state.audio.close();
            state.video.close();
        } catch (Throwable ignored) {
            // llama.cpp cannot take an error here
        }
    }
}
