package ffm.llama.model;

import java.io.IOException;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

/**
 * A file opened by the C library, for functions that take a {@code FILE *}
 */
record NativeFile(MemorySegment pointer) implements AutoCloseable {
    
    static NativeFile open(String path, long offset) throws Throwable {
        boolean windows = System.getProperty("os.name").startsWith("Windows");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment file = (MemorySegment) function("fopen", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS))
                    .invoke(arena.allocateFrom(path), arena.allocateFrom("rb"));
            if (file.address() == 0) throw new IOException("Cannot open " + path);
            NativeFile opened = new NativeFile(file);
            // A plain fseek cannot go past 2 GiB on Windows
            if ((int) function(windows ? "_fseeki64" : "fseeko", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT)).invoke(file, offset, 0) != 0) {
                opened.close();
                throw new IOException("Cannot read " + path + " from " + offset);
            }
            return opened;
        }
    }
    
    private static MethodHandle function(String name, FunctionDescriptor descriptor) {
        Linker linker = Linker.nativeLinker();
        return linker.downcallHandle(linker.defaultLookup().find(name)
                .orElseThrow(() -> new UnsupportedOperationException("The C library has no " + name)), descriptor);
    }
    
    @Override
    public void close() {
        try {
            int ignored = (int) function("fclose", FunctionDescriptor.of(JAVA_INT, ADDRESS)).invoke(pointer);
        } catch (Throwable t) {
            System.err.println("Warning: Failed to close file: " + t.getMessage());
        }
    }
}
