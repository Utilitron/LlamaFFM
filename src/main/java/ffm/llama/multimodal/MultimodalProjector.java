package ffm.llama.multimodal;

import ffm.llama.binding.BackendBindings;
import ffm.llama.binding.MtmdBindings;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * The part of a model that sees images or hears audio. llama.cpp keeps it in its own file, usually
 * named mmproj-*.gguf, which comes with the model. It needs libmtmd, see {@link MtmdBindings}.
 *
 * <pre>{@code
 * try (MultimodalProjector projector = new MultimodalProjector(model, "mmproj.gguf");
 *      Media image = Media.fromFile(projector, Path.of("cat.jpg"));
 *      MediaPrompt prompt = projector.tokenize("What is in this picture? " + projector.getMarker(), image)) {
 *     session.prefill(projector, prompt);
 *     System.out.println(session.generateToString(100));
 * }
 * }</pre>
 * Encoding media is not thread-safe: use one projector from one thread at a time.
 */
public final class MultimodalProjector implements AutoCloseable {
    
    /** The kinds of input and output that a projector file has, read without loading it */
    public record Capabilities(boolean vision, boolean audio, boolean audioOutput) {}
    
    private final MemorySegment handle;
    private final LlamaModel model;
    private final AtomicBoolean closed = new AtomicBoolean();
    
    public MultimodalProjector(LlamaModel model, String path) {
        this(model, path, ProjectorConfig.defaults());
    }
    
    /**
     * Load a projector for a model
     *
     * @throws IllegalArgumentException if the file does not exist
     * @throws IllegalStateException if llama.cpp cannot load it, for example because it belongs to another model
     * @throws UnsupportedOperationException if libmtmd is missing or too old
     */
    public MultimodalProjector(LlamaModel model, String path, ProjectorConfig config) {
        MtmdBindings.require();
        if (!Files.isRegularFile(Path.of(path))) throw new IllegalArgumentException("No such file: " + path);
        this.model = model;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment params = (MemorySegment) MtmdBindings.mtmd_context_params_default.invokeExact((SegmentAllocator) arena);
            MtmdBindings.USE_GPU.set(params, 0L, config.useGpu());
            if (config.device() != null) MtmdBindings.DEVICE.set(params, 0L, device(config.device()));
            MtmdBindings.PRINT_TIMINGS.set(params, 0L, config.printTimings());
            if (config.threads() > 0) MtmdBindings.N_THREADS.set(params, 0L, config.threads());
            if (config.mediaMarker() != null) MtmdBindings.MEDIA_MARKER.set(params, 0L, arena.allocateFrom(config.mediaMarker()));
            if (config.flashAttention() != null) MtmdBindings.FLASH_ATTN_TYPE.set(params, 0L, config.flashAttention().getValue());
            MtmdBindings.WARMUP.set(params, 0L, config.warmup());
            if (config.imageMinTokens() > 0) MtmdBindings.IMAGE_MIN_TOKENS.set(params, 0L, config.imageMinTokens());
            if (config.imageMaxTokens() > 0) MtmdBindings.IMAGE_MAX_TOKENS.set(params, 0L, config.imageMaxTokens());
            if (config.batchMaxTokens() > 0) MtmdBindings.BATCH_MAX_TOKENS.set(params, 0L, config.batchMaxTokens());
            
            handle = (MemorySegment) MtmdBindings.mtmd_init_from_file.invokeExact(arena.allocateFrom(path), model.ptr(), params);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load the projector " + path, t, IllegalStateException::new);
        }
        if (handle.equals(MemorySegment.NULL)) {
            throw new IllegalStateException("llama.cpp could not load the projector " + path
                    + ". Check that it belongs to this model; enable logging to see why");
        }
    }
    
    /** @return what a projector file can do, without loading it */
    public static Capabilities capabilities(String path) {
        MtmdBindings.require();
        if (!Files.isRegularFile(Path.of(path))) throw new IllegalArgumentException("No such file: " + path);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment caps = (MemorySegment) MtmdBindings.mtmd_get_cap_from_file.invokeExact((SegmentAllocator) arena, arena.allocateFrom(path));
            return new Capabilities(caps.get(ValueLayout.JAVA_BOOLEAN, 0), caps.get(ValueLayout.JAVA_BOOLEAN, 1), caps.get(ValueLayout.JAVA_BOOLEAN, 2));
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.capabilities failed", t, IllegalStateException::new);
        }
    }
    
    /** @return whether libmtmd is there and new enough */
    public static boolean isAvailable() {
        return MtmdBindings.isAvailable();
    }
    
    /** @return the marker that llama.cpp uses unless a projector is given another */
    public static String defaultMarker() {
        MtmdBindings.require();
        try {
            return NativeMemoryUtils.readCString((MemorySegment) MtmdBindings.mtmd_default_marker.invokeExact());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.defaultMarker failed", t, IllegalStateException::new);
        }
    }
    
    /** @return the text that marks where each image or audio goes in a prompt */
    public String getMarker() {
        try {
            return NativeMemoryUtils.readCString((MemorySegment) MtmdBindings.mtmd_get_marker.invokeExact(ptr()));
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.getMarker failed", t, IllegalStateException::new);
        }
    }
    
    public boolean supportsVision() {
        try {
            return (boolean) MtmdBindings.mtmd_support_vision.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.supportsVision failed", t, IllegalStateException::new);
        }
    }
    
    public boolean supportsAudio() {
        try {
            return (boolean) MtmdBindings.mtmd_support_audio.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.supportsAudio failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * @return whether the projector takes audio as it arrives, through an {@link AudioStream}
     * @throws UnsupportedOperationException if libmtmd is older than b13741
     */
    public boolean supportsAudioStream() {
        try {
            return (boolean) MtmdBindings.mtmd_support_audio_stream.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.supportsAudioStream failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * @return whether llama.cpp can read videos for this projector with ffmpeg: it has vision, and libmtmd is built with
     * {@code MTMD_VIDEO}. With a {@link VideoDecoder} of the application's own, any projector with vision reads videos
     * @throws UnsupportedOperationException if libmtmd is older than b12347
     */
    public boolean supportsVideo() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment caps = (MemorySegment) MtmdBindings.mtmd_helper_get_capabilities.invokeExact(
                    (SegmentAllocator) arena, model.ptr(), ptr());
            return caps.get(ValueLayout.JAVA_BOOLEAN, 3);
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.supportsVideo failed", t, IllegalStateException::new);
        }
    }
    
    /** @return the sample rate that audio must have, for example 16000, or -1 if the projector has no audio */
    public int getAudioSampleRate() {
        try {
            return (int) MtmdBindings.mtmd_get_audio_sample_rate.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.getAudioSampleRate failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * @return whether the model places image tokens in two dimensions (M-RoPE, as Qwen2-VL does). Its positions then
     * run ahead of its token count, see {@link MediaPrompt#getPositionCount()}
     */
    public boolean usesMrope() {
        try {
            return (boolean) MtmdBindings.mtmd_decode_use_mrope.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.usesMrope failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * Split a prompt into text and media chunks. Each marker in the text is replaced by the next media, in order.
     * Special tokens in the text, such as a chat template's, are read as such.
     *
     * @param addSpecial whether to add the model's start token, as for the first part of a conversation
     * @throws IllegalArgumentException if the number of markers and media differ, or a media cannot be used
     */
    public MediaPrompt tokenize(String text, boolean addSpecial, List<Media> media) {
        int markers = count(text, getMarker());
        if (markers != media.size()) {
            throw new IllegalArgumentException("The text has " + markers + " markers (" + getMarker() + ") but " + media.size() + " media were given");
        }
        for (Media item : media) item.markUsed();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment chunks = (MemorySegment) MtmdBindings.mtmd_input_chunks_init.invokeExact();
            MemorySegment input = arena.allocate(MtmdBindings.INPUT_TEXT);
            MemorySegment bytes = arena.allocateFrom(text);
            input.set(ValueLayout.ADDRESS, 0, bytes);
            input.set(ValueLayout.JAVA_LONG, 8, bytes.byteSize() - 1);
            input.set(ValueLayout.JAVA_BOOLEAN, 16, addSpecial);
            input.set(ValueLayout.JAVA_BOOLEAN, 17, true);
            MemorySegment bitmaps = arena.allocate(ValueLayout.ADDRESS, Math.max(1, media.size()));
            for (int i = 0; i < media.size(); i++) bitmaps.setAtIndex(ValueLayout.ADDRESS, i, media.get(i).ptr());
            int result = (int) MtmdBindings.mtmd_tokenize.invokeExact(ptr(), chunks, input, bitmaps, (long) media.size());
            if (result != 0) {
                MtmdBindings.mtmd_input_chunks_free.invokeExact(chunks);
                throw new IllegalArgumentException(result == 1 ? "The number of markers and media differ"
                        : "llama.cpp could not prepare the media (code " + result + "); enable logging to see why");
            }
            return new MediaPrompt(chunks);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to tokenize the prompt", t, IllegalStateException::new);
        }
    }
    
    public MediaPrompt tokenize(String text, Media... media) {
        return tokenize(text, true, List.of(media));
    }
    
    /**
     * Read a prompt into a context: text chunks are decoded, media chunks are encoded and then decoded
     *
     * @param position    where the prompt starts in the sequence
     * @param logitsLast  whether to keep the logits of the last token, to sample from them
     * @return the position after the prompt
     */
    public int evaluate(LlamaContext context, MediaPrompt prompt, int position, int sequence, boolean logitsLast) {
        int batchSize = context.getModelConfig().getBatchSize();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment next = arena.allocate(ValueLayout.JAVA_INT);
            next.set(ValueLayout.JAVA_INT, 0, position);
            int result = (int) MtmdBindings.mtmd_helper_eval_chunks.invokeExact(ptr(), context.ptr(), prompt.ptr(),
                    position, sequence, batchSize, logitsLast, next);
            if (result != 0) {
                throw new IllegalStateException("llama.cpp could not read the prompt (code " + result + "); enable logging to see why");
            }
            return next.get(ValueLayout.JAVA_INT, 0);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the prompt", t, IllegalStateException::new);
        }
    }
    
    /** @return the model that the projector was loaded for */
    public LlamaModel getModel() {
        return model;
    }
    
    MemorySegment ptr() {
        if (closed.get()) throw new IllegalStateException("The projector is closed");
        return handle;
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            MtmdBindings.mtmd_free.invokeExact(handle);
        } catch (Throwable t) {
            throw NativeCalls.failure("MultimodalProjector.close failed", t, IllegalStateException::new);
        }
    }
    
    private static int count(String text, String marker) {
        int count = 0;
        for (int i = text.indexOf(marker); i >= 0; i = text.indexOf(marker, i + marker.length())) count++;
        return count;
    }
    
    private static MemorySegment device(String name) throws Throwable {
        long count = (long) BackendBindings.ggml_backend_dev_count.invokeExact();
        for (long i = 0; i < count; i++) {
            MemorySegment device = (MemorySegment) BackendBindings.ggml_backend_dev_get.invokeExact(i);
            if (name.equals(NativeMemoryUtils.readCString((MemorySegment) BackendBindings.ggml_backend_dev_name.invokeExact(device)))) return device;
        }
        throw new IllegalArgumentException("No device named " + name);
    }
}
