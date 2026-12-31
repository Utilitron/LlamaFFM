package ffm.llama.binding;

import java.io.File;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

/**
 * Probe‑safe loader for the native <code>llama</code> shared library.
 * <p>
 * The library is loaded exactly once, on the first successful call to
 * {@link #load()}.  Before that, you can safely check
 * {@link #isLoaded()} / {@link #isAttempted()} without triggering a
 * JVM‑crashing {@link UnsatisfiedLinkError} (the error will still be
 * thrown, but only inside {@code load()} itself and after the class
 * has been fully initialised).
 * <p>The first of these that exists is used:
 * <ol>
 *   <li>The file that the environment variable <code>LLAMA_LIB_PATH</code>
 *       names (e.g., <code>/opt/llama/libllama.so</code>).</li>
 *   <li>The library inside the LlamaFFM jar, if it has one for this
 *       platform. It is unpacked into the user's cache directory, or into
 *       the one that the system property <code>llamaffm.native.dir</code>
 *       names.</li>
 *   <li>{@code System.loadLibrary("llama")}, which searches the standard
 *       <code>java.library.path</code>.</li>
 * </ol>
 * llama.cpp can keep its CPU and GPU code in separate files, as its own
 * releases do. {@link LlamaBindings} loads those from the directory of the library.
 *
 * <p>Thread‑safety: all public methods are either atomic read‑only or
 * {@code synchronized} so that initialisation happens exactly once.
 */
public final class LlamaLoader {
    private static volatile boolean loaded = false;
    private static volatile boolean attempted = false;
    private static UnsatisfiedLinkError loadException = null;
    private static Path directory = null;
    
    private LlamaLoader() {}
    
    /**
     * Loads the native library exactly once.
     *
     * @throws UnsatisfiedLinkError  if the library cannot be found
     * @throws IllegalStateException if a previous attempt already failed
     */
    public static synchronized void load() throws UnsatisfiedLinkError {
        if (attempted) {
            if (!loaded) throw new IllegalStateException("llama library failed to load previously", loadException);
            return;
        }
        attempted = true;
        try {
            directory = loadLibrary();
            loaded = true;
        } catch (UnsatisfiedLinkError e) {
            loadException = e;
            throw e;
        }
    }
    
    /** @return the directory of the library, or null if it is not known */
    private static Path loadLibrary() {
        String path = System.getenv("LLAMA_LIB_PATH");
        if (path != null) {
            if (NativeLibrary.platform().startsWith("windows")) loadDependencies(directoryOf(Path.of(path)));
            System.load(path);
            return directoryOf(Path.of(path));
        }
        
        UnsatisfiedLinkError bundledError = null;
        String resources = NativeLibrary.resourceDirectory(NativeLibrary.platform());
        if (NativeLibrary.isBundled(resources)) {
            try {
                Path last = null;
                for (Path library : NativeLibrary.unpack(resources)) {
                    System.load(library.toString());
                    last = library;
                }
                return directoryOf(last);
            } catch (IOException | UnsatisfiedLinkError e) {
                bundledError = new UnsatisfiedLinkError("Cannot use the llama.cpp library in the LlamaFFM jar: " + e.getMessage()
                        + ". Install what is missing (see the README), or set LLAMA_LIB_PATH to your own build.");
                bundledError.initCause(e);
            }
        }
        
        try {
            System.loadLibrary("llama");
        } catch (UnsatisfiedLinkError e) {
            if (bundledError != null) throw bundledError;
            UnsatisfiedLinkError error = new UnsatisfiedLinkError("This LlamaFFM jar has no llama.cpp library for "
                    + NativeLibrary.platform() + ", and none was found: " + e.getMessage()
                    + ". Set LLAMA_LIB_PATH to the path of your own build.");
            error.initCause(e);
            throw error;
        }
        for (String entry : System.getProperty("java.library.path", "").split(File.pathSeparator)) {
            Path library = Path.of(entry, System.mapLibraryName("llama"));
            if (Files.exists(library)) return directoryOf(library);
        }
        return null;
    }
    
    /**
     * Loads the libraries that llama.dll needs, because Windows does not look for them next to it.
     * Failures are ignored here: Windows may find a library elsewhere, and if not, loading llama.dll fails.
     */
    private static void loadDependencies(Path directory) {
        tryLoad(directory.resolve("libomp.dll"));
        tryLoad(directory.resolve("ggml-base.dll"));
        if (tryLoad(directory.resolve("ggml.dll"))) return;
        
        // In a build without separate backends, ggml.dll needs them too
        try (var backends = Files.newDirectoryStream(directory, "ggml-*.dll")) {
            for (Path backend : backends) tryLoad(backend);
        } catch (IOException ignored) {
            return;
        }
        tryLoad(directory.resolve("ggml.dll"));
    }
    
    private static boolean tryLoad(Path library) {
        if (!Files.exists(library)) return false;
        try {
            System.load(library.toString());
            return true;
        } catch (UnsatisfiedLinkError e) {
            return false;
        }
    }
    
    /** @return the directory of the loaded library, or null if it is not known */
    static Path directory() { return directory; }
    
    private static Path directoryOf(Path library) {
        try {
            return library.toRealPath().getParent();
        } catch (IOException e) {
            return library.toAbsolutePath().getParent();
        }
    }
    
    /**
     * Loads the CPU and GPU backends if they are separate files. On its own, llama.cpp only looks for them
     * in the working directory and next to the java executable. {@link LlamaBindings} calls this once its
     * logger is in place, because llama.cpp reports every backend it loads.
     */
    static synchronized void loadBackends() {
        if (directory == null) return;
        Optional<MemorySegment> count = findInGgml("ggml_backend_reg_count");
        Optional<MemorySegment> loadAll = findInGgml("ggml_backend_load_all_from_path");
        if (count.isEmpty() || loadAll.isEmpty()) return;
        
        Linker linker = Linker.nativeLinker();
        try (Arena arena = Arena.ofConfined()) {
            // Above 0 if the backends are part of the library
            long registered = (long) linker.downcallHandle(count.get(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG)).invokeExact();
            if (registered > 0) return;
            linker.downcallHandle(loadAll.get(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
                    .invokeExact(arena.allocateFrom(directory.toString()));
        } catch (Throwable t) {
            throw new IllegalStateException("Failed to load the llama.cpp backends from " + directory, t);
        }
    }
    
    private static Optional<MemorySegment> findInGgml(String function) {
        return SymbolLookup.loaderLookup().find(function).or(() -> {
            try {
                // Windows does not search the dependencies of llama.dll, but it has already loaded this one
                return SymbolLookup.libraryLookup(System.mapLibraryName("ggml"), Arena.global()).find(function);
            } catch (IllegalArgumentException e) {
                return Optional.empty();
            }
        });
    }
    
    public static boolean isLoaded() { return loaded; }
    public static boolean isAttempted() { return attempted; }
}
