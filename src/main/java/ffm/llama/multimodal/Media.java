package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * An image or a piece of audio to put in a prompt. Close it when it is no longer needed.
 * <p>Files are read by llama.cpp: JPEG, PNG, GIF, BMP, TGA and PNM images, and WAV, MP3 and FLAC audio.
 * Audio is converted to the rate that the projector needs, so a file is tied to the projector that read it.
 */
public final class Media implements AutoCloseable {
    
    private final MemorySegment bitmap;
    private final AtomicBoolean closed = new AtomicBoolean();
    
    private Media(MemorySegment bitmap) {
        this.bitmap = bitmap;
    }
    
    /**
     * Read an image or audio file
     *
     * @throws IllegalArgumentException if the file cannot be read, or its format is not one that llama.cpp knows
     */
    public static Media fromFile(MultimodalProjector projector, Path file) {
        if (!Files.isRegularFile(file)) throw new IllegalArgumentException("No such file: " + file);
        try {
            return fromBytes(projector, Files.readAllBytes(file));
        } catch (java.io.IOException e) {
            throw new IllegalArgumentException("Cannot read " + file, e);
        }
    }
    
    /**
     * Read an image or audio file that is already in memory
     *
     * @throws IllegalArgumentException if its format is not one that llama.cpp knows
     */
    public static Media fromBytes(MultimodalProjector projector, byte[] file) {
        if (file.length == 0) throw new IllegalArgumentException("The file is empty");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buffer = arena.allocateFrom(ValueLayout.JAVA_BYTE, file);
            MemorySegment options = defaultOptions(arena);
            MemorySegment wrapper = (MemorySegment) MtmdBindings.mtmd_helper_bitmap_init_from_buf.invokeExact(
                    (SegmentAllocator) arena, projector.ptr(), buffer, (long) file.length, false, options);
            MemorySegment bitmap = wrapper.get(ValueLayout.ADDRESS, 0);
            MemorySegment video = wrapper.get(ValueLayout.ADDRESS, ValueLayout.ADDRESS.byteSize());
            if (!video.equals(MemorySegment.NULL)) {
                MtmdBindings.mtmd_helper_video_free.invokeExact(video);
                if (!bitmap.equals(MemorySegment.NULL)) MtmdBindings.mtmd_bitmap_free.invokeExact(bitmap);
                throw new IllegalArgumentException("Videos are not supported yet");
            }
            if (bitmap.equals(MemorySegment.NULL)) {
                throw new IllegalArgumentException("llama.cpp cannot read this file as an image or audio");
            }
            return new Media(bitmap);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to read the media", t);
        }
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
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to create the image", t);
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
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to create the audio", t);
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
    
    /** @return whether this is audio rather than an image */
    public boolean isAudio() {
        try {
            return (boolean) MtmdBindings.mtmd_bitmap_is_audio.invokeExact(ptr());
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }
    
    /** @return the width of an image in pixels, or the number of samples of audio */
    public int getWidth() {
        try {
            return (int) MtmdBindings.mtmd_bitmap_get_nx.invokeExact(ptr());
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }
    
    /** @return the height of an image in pixels, or 1 for audio */
    public int getHeight() {
        try {
            return (int) MtmdBindings.mtmd_bitmap_get_ny.invokeExact(ptr());
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }
    
    /** @return the pixels of an image as RGB bytes, or the samples of audio as floats in native byte order */
    public byte[] getData() {
        try {
            long size = (long) MtmdBindings.mtmd_bitmap_get_n_bytes.invokeExact(ptr());
            MemorySegment data = (MemorySegment) MtmdBindings.mtmd_bitmap_get_data.invokeExact(ptr());
            return data.reinterpret(size).toArray(ValueLayout.JAVA_BYTE);
        } catch (Throwable t) {
            throw new IllegalStateException(t);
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
            throw new IllegalStateException(t);
        }
    }
    
    public void setId(String id) {
        try (Arena arena = Arena.ofConfined()) {
            MtmdBindings.mtmd_bitmap_set_id.invokeExact(ptr(), arena.allocateFrom(id));
        } catch (Throwable t) {
            throw new IllegalStateException(t);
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
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }
}
