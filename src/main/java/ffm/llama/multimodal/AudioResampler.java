package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;
import ffm.llama.utils.NativeCalls;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Changes the rate of audio as it arrives, such as a microphone's 48 kHz to the 16 kHz of a projector, as llama.cpp's
 * {@code mtmd_helper_resampler}. It keeps state between calls, so use one for each stream.
 */
public final class AudioResampler implements AutoCloseable {
    
    private final MemorySegment handle;
    private final AtomicBoolean closed = new AtomicBoolean();
    
    /** @throws UnsupportedOperationException if libmtmd is missing or older than b13741 */
    public AudioResampler(int rateIn, int rateOut) {
        MtmdBindings.require();
        if (rateIn <= 0 || rateOut <= 0) throw new IllegalArgumentException("Rates must be positive");
        try {
            handle = (MemorySegment) MtmdBindings.mtmd_helper_resampler_init.invokeExact(rateIn, rateOut);
        } catch (Throwable t) {
            throw NativeCalls.failure("Creating the AudioResampler failed", t, IllegalStateException::new);
        }
        if (handle.equals(MemorySegment.NULL)) throw new IllegalArgumentException("llama.cpp cannot resample " + rateIn + " Hz to " + rateOut + " Hz");
    }
    
    /** @return the samples at the new rate that the input makes so far, which may be none */
    public float[] process(float[] samples) {
        if (closed.get()) throw new IllegalStateException("The resampler is closed");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment in = samples.length == 0 ? MemorySegment.NULL : arena.allocateFrom(ValueLayout.JAVA_FLOAT, samples);
            long n = (long) MtmdBindings.mtmd_helper_resampler_process.invokeExact(handle, in, (long) samples.length, out);
            if (n < 0) throw new IllegalStateException("llama.cpp could not resample the audio");
            if (n == 0) return new float[0];
            return out.get(ValueLayout.ADDRESS, 0).reinterpret(n * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioResampler.process failed", t, IllegalStateException::new);
        }
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            MtmdBindings.mtmd_helper_resampler_free.invokeExact(handle);
        } catch (Throwable t) {
            throw NativeCalls.failure("AudioResampler.close failed", t, IllegalStateException::new);
        }
    }
}
