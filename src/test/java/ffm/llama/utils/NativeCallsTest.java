package ffm.llama.utils;

import org.junit.jupiter.api.Test;

import java.io.IOException;

import static org.junit.jupiter.api.Assertions.*;

class NativeCallsTest {
    
    @Test
    void runtimeExceptionsPassThrough() {
        UnsupportedOperationException missing = new UnsupportedOperationException("The loaded llama.cpp build has no llama_x");
        assertSame(missing, NativeCalls.failure("Failed to do x", missing));
        IllegalArgumentException bad = new IllegalArgumentException("bad");
        assertSame(bad, NativeCalls.failure("Failed to do x", bad, IllegalStateException::new));
    }
    
    @Test
    void errorsAreThrown() {
        OutOfMemoryError error = new OutOfMemoryError();
        assertSame(error, assertThrows(OutOfMemoryError.class, () -> NativeCalls.failure("Failed to do x", error)));
    }
    
    @Test
    void checkedExceptionsAreWrapped() {
        IOException io = new IOException("disk");
        RuntimeException wrapped = NativeCalls.failure("Failed to do x", io);
        assertEquals(RuntimeException.class, wrapped.getClass());
        assertEquals("Failed to do x", wrapped.getMessage());
        assertSame(io, wrapped.getCause());
        assertInstanceOf(IllegalStateException.class, NativeCalls.failure("Failed", io, IllegalStateException::new));
    }
}
