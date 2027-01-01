package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;
import ffm.llama.utils.NativeCalls;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Audio that arrives as it is recorded, as llama.cpp's {@code mtmd_audio_stream}: it turns the samples into rows of
 * input for the model, one row a position, and keeps the encoder's state between calls. {@link LiveTranscriber} runs
 * it with a model. This API of llama.cpp is experimental and may change.
 * <p>Models: Voxtral Realtime, LFM3-Audio, Gemma 4's audio, Higgs Audio, VibeVoice ASR, Moshi and Fish realtime.
 */
public final class AudioStream implements AutoCloseable {
    
    private final MemorySegment handle;
    private final int embeddingSize;
    private final int stepMs;
    private final AtomicBoolean closed = new AtomicBoolean();
    
    private AudioStream(MemorySegment handle, int embeddingSize, int stepMs) {
        this.handle = handle;
        this.embeddingSize = embeddingSize;
        this.stepMs = stepMs;
    }
    
    /** Open a stream with llama.cpp's defaults: 320 ms of audio a step, and no prompt */
    public static AudioStream open(MultimodalProjector projector) {
        return open(projector, 0, new int[0]);
    }
    
    /**
     * Open a stream
     *
     * @param stepMs audio encoded at each step, rounded up to the model's own step, or 0 for llama.cpp's default
     * @param prompt tokens that go out with the first rows, such as {@link LiveTranscriber#livePrompt} for LFM3-Audio
     * @throws UnsupportedOperationException if the projector has no live audio, or libmtmd is older than b12347
     */
    public static AudioStream open(MultimodalProjector projector, int stepMs, int[] prompt) {
        if (!projector.supportsAudioStream()) throw new UnsupportedOperationException("This projector does not take live audio");
        // The prompt has to outlive the stream, which reads it at its first steps
        Arena promptArena = Arena.ofAuto();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment params = (MemorySegment) MtmdBindings.mtmd_audio_stream_params_default.invokeExact((SegmentAllocator) arena);
            if (stepMs > 0) params.set(ValueLayout.JAVA_INT, 0, stepMs);
            if (prompt.length > 0) {
                params.set(ValueLayout.ADDRESS, 8, promptArena.allocateFrom(ValueLayout.JAVA_INT, prompt));
                params.set(ValueLayout.JAVA_LONG, 16, prompt.length);
            }
            int step = params.get(ValueLayout.JAVA_INT, 0);
            MemorySegment handle = (MemorySegment) MtmdBindings.mtmd_audio_stream_init.invokeExact(projector.ptr(), params);
            if (handle.equals(MemorySegment.NULL)) throw new IllegalStateException("llama.cpp could not open the audio stream; enable logging to see why");
            AudioStream stream = new AudioStream(handle, projector.getModel().getArchitecture().inputEmbeddingSize(), step);
            stream.keep = promptArena;
            return stream;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to open the audio stream", t, IllegalStateException::new);
        }
    }
    
    /** Holds the prompt's memory while the stream lives */
    @SuppressWarnings("unused")
    private Arena keep;
    
    /** The audio encoded at each step, in milliseconds */
    public int getStepMs() {
        return stepMs;
    }
    
    /** The size of each row, the model's input embedding size */
    public int getEmbeddingSize() {
        return embeddingSize;
    }
    
    /**
     * Add samples: one channel from -1 to 1, at {@link MultimodalProjector#getAudioSampleRate()}
     *
     * @return false if the stream has ended and takes no more
     */
    public boolean push(float[] samples) {
        if (samples.length == 0) return true;
        try (Arena arena = Arena.ofConfined()) {
            int result = (int) MtmdBindings.mtmd_audio_stream_push.invokeExact(ptr(), arena.allocateFrom(ValueLayout.JAVA_FLOAT, samples), (long) samples.length);
            return result == 0;
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.push failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * Pad the audio so that every row it holds can be made
     *
     * @param end false on a pause, to get what was said so far, and true when no more audio will come
     * @return false if the stream had already ended
     */
    public boolean flush(boolean end) {
        try {
            return (int) MtmdBindings.mtmd_audio_stream_flush.invokeExact(ptr(), end) == 0;
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.flush failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * Make the next rows
     *
     * @param lastToken the token sampled from the last row, or -1 before the first
     * @return the number of rows ready, which {@link #getRows} gives; 0 if more audio is needed; -1 at the end
     * @throws IllegalStateException if llama.cpp fails
     */
    public int step(int lastToken) {
        try {
            int result = (int) MtmdBindings.mtmd_audio_stream_step.invokeExact(ptr(), lastToken);
            if (result == -2) throw new IllegalStateException("The audio stream failed; enable logging to see why");
            return result;
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.step failed", t, IllegalStateException::new);
        }
    }
    
    /** The rows of the last step, one after another, each {@link #getEmbeddingSize()} long */
    public float[] getRows(int rows) {
        try {
            MemorySegment data = (MemorySegment) MtmdBindings.mtmd_audio_stream_get_output_embd.invokeExact(ptr());
            return data.reinterpret((long) rows * embeddingSize * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.getRows failed", t, IllegalStateException::new);
        }
    }
    
    /** Whether the rows of the last step start a new sequence, so that the model forgets what came before them */
    public boolean isSequenceStart() {
        try {
            return (boolean) MtmdBindings.mtmd_audio_stream_is_seq_start.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.isSequenceStart failed", t, IllegalStateException::new);
        }
    }
    
    /** Rows whose text has been sampled, the prompt's included */
    public long getRowCount() {
        try {
            return (long) MtmdBindings.mtmd_audio_stream_get_n_rows.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.getRowCount failed", t, IllegalStateException::new);
        }
    }
    
    /** Rows up to the end of the last flush. Once {@link #getRowCount()} reaches it, the flushed audio's text is out */
    public long getFlushedRowCount() {
        try {
            return (long) MtmdBindings.mtmd_audio_stream_get_n_rows_flushed.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.getFlushedRowCount failed", t, IllegalStateException::new);
        }
    }
    
    private MemorySegment ptr() {
        if (closed.get()) throw new IllegalStateException("The audio stream is closed");
        return handle;
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            MtmdBindings.mtmd_audio_stream_free.invokeExact(handle);
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioStream.close failed", t, IllegalStateException::new);
        }
    }
}
