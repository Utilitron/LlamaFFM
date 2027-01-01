package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * An image, a piece of audio or a video to put in a prompt. Close it when it is no longer needed.
 * <p>Files are read by llama.cpp: JPEG, PNG, GIF, BMP, TGA and PNM images, WAV, MP3 and FLAC audio, and videos.
 * Audio is converted to the rate that the projector needs, so a file is tied to the projector that read it.
 * <p>llama.cpp reads a video with ffmpeg, which libmtmd must be built with ({@code MTMD_VIDEO}) and which must be
 * installed, or with a {@link VideoDecoder} of the application's own. It reads the frames while it tokenizes the
 * prompt, so a video goes into one prompt only.
 */
public final class Media implements AutoCloseable {
    
    private final MemorySegment bitmap;
    /** For a video: llama.cpp's reader, which the bitmap reads the frames from. Otherwise NULL */
    private final MemorySegment video;
    private final NativeVideoDecoder decoder;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final AtomicBoolean used = new AtomicBoolean();
    
    private Media(MemorySegment bitmap) {
        this(bitmap, MemorySegment.NULL, null);
    }
    
    private Media(MemorySegment bitmap, MemorySegment video, NativeVideoDecoder decoder) {
        this.bitmap = bitmap;
        this.video = video;
        this.decoder = decoder;
    }
    
    /**
     * What kind of media a file holds, and its size, from its headers only
     *
     * @param type       IMAGE, AUDIO, VIDEO, or UNKNOWN if llama.cpp does not know the format
     * @param width      of an image or of a video's frames
     * @param height     of an image or of a video's frames
     * @param sampleRate of audio, at the file's own rate
     * @param duration   of audio or a video in seconds, or -1 if not known
     * @param frameCount of a video, or -1 if not known
     */
    public record Info(Type type, int width, int height, int sampleRate, float duration, int frameCount) {
        public enum Type { UNKNOWN, IMAGE, AUDIO, VIDEO }
    }
    
    /**
     * Read what kind of media a file holds without decoding it. Videos are read with ffprobe, or the options' decoder
     *
     * @throws UnsupportedOperationException if libmtmd is missing or older than b13576
     */
    public static Info probe(byte[] file, VideoOptions options) {
        MtmdBindings.require();
        try (Arena arena = Arena.ofConfined()) {
            NativeVideoDecoder decoder = options.decoder() != null ? new NativeVideoDecoder(options.decoder()) : null;
            try {
                MemorySegment buffer = arena.allocateFrom(ValueLayout.JAVA_BYTE, file);
                MemorySegment out = arena.allocate(MtmdBindings.MEDIA_META);
                int result = (int) MtmdBindings.mtmd_helper_get_media_meta.invokeExact(buffer, (long) file.length,
                        options(arena, options, decoder), out);
                int type = out.get(ValueLayout.JAVA_INT, 0);
                if (result != 0 || type < 0 || type > 3) return new Info(Info.Type.UNKNOWN, 0, 0, 0, -1, -1);
                return new Info(Info.Type.values()[type], out.get(ValueLayout.JAVA_INT, 4), out.get(ValueLayout.JAVA_INT, 8),
                        out.get(ValueLayout.JAVA_INT, 12), out.get(ValueLayout.JAVA_FLOAT, 16), out.get(ValueLayout.JAVA_INT, 20));
            } finally {
                if (decoder != null) decoder.close();
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the media", t, IllegalStateException::new);
        }
    }
    
    /**
     * Read an image, audio or video file, a video with the {@linkplain VideoOptions#defaults() default options}
     *
     * @throws IllegalArgumentException if the file cannot be read, or its format is not one that llama.cpp knows
     */
    public static Media fromFile(MultimodalProjector projector, Path file) {
        return fromFile(projector, file, VideoOptions.defaults());
    }
    
    /**
     * Read an image, audio or video file
     *
     * @throws IllegalArgumentException if the file cannot be read, or its format is not one that llama.cpp knows
     */
    public static Media fromFile(MultimodalProjector projector, Path file, VideoOptions options) {
        if (!Files.isRegularFile(file)) throw new IllegalArgumentException("No such file: " + file);
        try {
            return fromBytes(projector, Files.readAllBytes(file), options);
        } catch (java.io.IOException e) {
            throw new IllegalArgumentException("Cannot read " + file, e);
        }
    }
    
    /**
     * Read an image, audio or video file that is already in memory, a video with the default options
     *
     * @throws IllegalArgumentException if its format is not one that llama.cpp knows
     */
    public static Media fromBytes(MultimodalProjector projector, byte[] file) {
        return fromBytes(projector, file, VideoOptions.defaults());
    }
    
    /**
     * Read an image, audio or video file that is already in memory
     *
     * @throws IllegalArgumentException if its format is not one that llama.cpp knows, or it is a video and the
     *                                  projector has no vision
     */
    public static Media fromBytes(MultimodalProjector projector, byte[] file, VideoOptions options) {
        if (file.length == 0) throw new IllegalArgumentException("The file is empty");
        NativeVideoDecoder decoder = options.decoder() != null ? new NativeVideoDecoder(options.decoder()) : null;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buffer = arena.allocateFrom(ValueLayout.JAVA_BYTE, file);
            MemorySegment wrapper = (MemorySegment) MtmdBindings.mtmd_helper_bitmap_init_from_buf.invokeExact(
                    (SegmentAllocator) arena, projector.ptr(), buffer, (long) file.length, false, options(arena, options, decoder));
            MemorySegment bitmap = wrapper.get(ValueLayout.ADDRESS, 0);
            MemorySegment video = wrapper.get(ValueLayout.ADDRESS, ValueLayout.ADDRESS.byteSize());
            if (bitmap.equals(MemorySegment.NULL)) {
                if (!video.equals(MemorySegment.NULL)) MtmdBindings.mtmd_helper_video_free.invokeExact(video);
                throw new IllegalArgumentException("llama.cpp cannot read this file as an image, audio or video. "
                        + "A video needs ffmpeg and a libmtmd built with MTMD_VIDEO, or a VideoDecoder; enable logging to see why");
            }
            if (video.equals(MemorySegment.NULL)) {
                if (decoder != null) decoder.close();
                return new Media(bitmap);
            }
            return new Media(bitmap, video, decoder);
        } catch (Throwable t) {
            if (decoder != null) decoder.close();
            if (t instanceof RuntimeException e) throw e;
            throw new IllegalStateException("Failed to read the media", t);
        }
    }
    
    /** The build's defaults, with the video options written over them */
    private static MemorySegment options(Arena arena, VideoOptions video, NativeVideoDecoder decoder) throws Throwable {
        MemorySegment options = defaultOptions(arena);
        if (MtmdBindings.VIDEO_PROBLEM != null) {
            // The build's own defaults still read images, audio and videos
            if (video.equals(VideoOptions.defaults())) return options;
            throw new UnsupportedOperationException(MtmdBindings.VIDEO_PROBLEM);
        }
        if (decoder != null && !MtmdBindings.VIDEO_HAS_DECODER) {
            throw new UnsupportedOperationException("A VideoDecoder needs libmtmd b13576 or newer. This build reads videos only with ffmpeg");
        }
        options.set(ValueLayout.JAVA_FLOAT, MtmdBindings.VIDEO_FPS_TARGET, video.fps());
        options.set(ValueLayout.JAVA_LONG, MtmdBindings.VIDEO_TIMESTAMP_INTERVAL_MS, video.timestampIntervalMs());
        options.set(ValueLayout.JAVA_BOOLEAN, MtmdBindings.VIDEO_NO_SOUNDTRACK, !video.soundtrack());
        // libmtmd keeps the directory only while it opens the video
        options.set(ValueLayout.ADDRESS, MtmdBindings.VIDEO_FFMPEG_BIN_DIR, video.ffmpegDirectory() == null
                ? MemorySegment.NULL : arena.allocateFrom(video.ffmpegDirectory().toString()));
        // Before b13576 the struct ends before the decoder, and the next field of the options is there
        if (MtmdBindings.VIDEO_HAS_DECODER) {
            options.set(ValueLayout.ADDRESS, MtmdBindings.VIDEO_DECODER, decoder == null ? MemorySegment.NULL : decoder.struct());
        }
        return options;
    }
    
    /**
     * An image from its pixels
     *
     * @param rgb three bytes for each pixel, red, green and blue, row by row from the top left
     */
    public static Media fromRgb(int width, int height, byte[] rgb) {
        MtmdBindings.require();
        if (width <= 0 || height <= 0) throw new IllegalArgumentException("The image must be at least 1 by 1");
        if ((long) width * height * 3 != rgb.length) {
            throw new IllegalArgumentException("An image of " + width + " by " + height + " needs " + (long) width * height * 3 + " bytes, got " + rgb.length);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment data = arena.allocateFrom(ValueLayout.JAVA_BYTE, rgb);
            return checked((MemorySegment) MtmdBindings.mtmd_bitmap_init.invokeExact(width, height, data));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to create the image", t, IllegalStateException::new);
        }
    }
    
    /**
     * Audio from its samples: one channel, from -1 to 1, at {@link MultimodalProjector#getAudioSampleRate()}
     */
    public static Media fromAudio(float[] samples) {
        MtmdBindings.require();
        if (samples.length == 0) throw new IllegalArgumentException("The audio is empty");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment data = arena.allocateFrom(ValueLayout.JAVA_FLOAT, samples);
            return checked((MemorySegment) MtmdBindings.mtmd_bitmap_init_from_audio.invokeExact((long) samples.length, data));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to create the audio", t, IllegalStateException::new);
        }
    }
    
    private static Media checked(MemorySegment bitmap) {
        if (bitmap.equals(MemorySegment.NULL)) throw new IllegalStateException("llama.cpp could not create the media");
        return new Media(bitmap);
    }
    
    static MemorySegment defaultOptions(Arena arena) throws Throwable {
        // Room for every build's version of the struct; what a build does not write stays zero, its default
        return (MemorySegment) MtmdBindings.mtmd_helper_init_opt_default.invokeExact((SegmentAllocator) arena);
    }
    
    /** @return whether this is a video */
    public boolean isVideo() {
        return !video.equals(MemorySegment.NULL);
    }
    
    /** A video's frames are read once, into the first prompt it is tokenized into */
    void markUsed() {
        if (isVideo() && !used.compareAndSet(false, true)) {
            throw new IllegalStateException("A video goes into one prompt only. Read it again for another");
        }
    }
    
    /** @return whether this is audio rather than an image */
    public boolean isAudio() {
        try {
            return (boolean) MtmdBindings.mtmd_bitmap_is_audio.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.isAudio failed", t, IllegalStateException::new);
        }
    }
    
    /** @return the width of an image in pixels, or the number of samples of audio. 0 for a video */
    public int getWidth() {
        try {
            return (int) MtmdBindings.mtmd_bitmap_get_nx.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.getWidth failed", t, IllegalStateException::new);
        }
    }
    
    /** @return the height of an image in pixels, or 1 for audio */
    public int getHeight() {
        try {
            return (int) MtmdBindings.mtmd_bitmap_get_ny.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.getHeight failed", t, IllegalStateException::new);
        }
    }
    
    /** @return the pixels of an image as RGB bytes, or the samples of audio as floats in native byte order */
    public byte[] getData() {
        try {
            long size = (long) MtmdBindings.mtmd_bitmap_get_n_bytes.invokeExact(ptr());
            MemorySegment data = (MemorySegment) MtmdBindings.mtmd_bitmap_get_data.invokeExact(ptr());
            return data.reinterpret(size).toArray(ValueLayout.JAVA_BYTE);
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.getData failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * @return the media's id, which llama.cpp gives each chunk made from it. A file's id is the SHA-256 of its bytes,
     * and other media have none (an empty string) until one is set
     */
    public String getId() {
        try {
            MemorySegment id = (MemorySegment) MtmdBindings.mtmd_bitmap_get_id.invokeExact(ptr());
            return id.equals(MemorySegment.NULL) ? "" : NativeMemoryUtils.readCString(id);
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.getId failed", t, IllegalStateException::new);
        }
    }
    
    public void setId(String id) {
        try (Arena arena = Arena.ofConfined()) {
            MtmdBindings.mtmd_bitmap_set_id.invokeExact(ptr(), arena.allocateFrom(id));
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.setId failed", t, IllegalStateException::new);
        }
    }
    
    MemorySegment ptr() {
        if (closed.get()) throw new IllegalStateException("The media is closed");
        return bitmap;
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            MtmdBindings.mtmd_bitmap_free.invokeExact(bitmap);
            if (!video.equals(MemorySegment.NULL)) MtmdBindings.mtmd_helper_video_free.invokeExact(video);
        } catch (Throwable t) {
            throw NativeCalls.failure("Media.close failed", t, IllegalStateException::new);
        } finally {
            if (decoder != null) decoder.close();
        }
    }
}
