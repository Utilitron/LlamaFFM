package ffm.llama.utils;

import java.util.function.BiFunction;

/**
 * The exception to throw when a call into llama.cpp fails.
 * <p>{@code MethodHandle.invokeExact} declares {@code Throwable}, so every native call needs a catch. What it
 * catches is mostly not a native failure: an {@link UnsupportedOperationException} for a function that the loaded
 * build lacks, or an {@link IllegalArgumentException} from the Java side. Those, and errors, go through unchanged,
 * so callers can tell them apart; only a checked exception is wrapped.
 */
public final class NativeCalls {
    
    private NativeCalls() {}
    
    /** The runtime exception to throw for a failed native call, wrapping only checked exceptions */
    public static RuntimeException failure(String message, Throwable cause) {
        return failure(message, cause, RuntimeException::new);
    }
    
    /**
     * @param wrap makes the exception for a checked cause, for example {@code IllegalStateException::new}
     */
    public static RuntimeException failure(String message, Throwable cause, BiFunction<String, Throwable, ? extends RuntimeException> wrap) {
        if (cause instanceof RuntimeException runtime) return runtime;
        if (cause instanceof Error error) throw error;
        return wrap.apply(message, cause);
    }
}
