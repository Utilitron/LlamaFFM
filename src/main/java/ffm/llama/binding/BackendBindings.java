package ffm.llama.binding;

import ffm.llama.config.ThreadPlacement;
import ffm.llama.enums.NumaStrategy;
import ffm.llama.utils.NativeCalls;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.util.Optional;

import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for devices, and for the parts of llama.cpp that place a model and its threads on them.
 */
public final class BackendBindings {
    
    // Loads the library first
    static {
        LlamaBindings.init();
    }
    
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP = SymbolLookup.loaderLookup();
    
    public static final VarHandle MODEL_DEVICES = LlamaBindings.modelField("devices", ADDRESS);
    public static final VarHandle MODEL_SPLIT_MODE = LlamaBindings.modelField("split_mode", JAVA_INT);
    public static final VarHandle MODEL_MAIN_GPU = LlamaBindings.modelField("main_gpu", JAVA_INT);
    public static final VarHandle MODEL_TENSOR_SPLIT = LlamaBindings.modelField("tensor_split", ADDRESS);
    
    public static final MethodHandle llama_model_load_from_splits = LlamaBindings.bind("llama_model_load_from_splits",
            FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, LlamaBindings.MODEL_PARAMS_LAYOUT));
    public static final MethodHandle llama_attach_threadpool = LlamaBindings.bind("llama_attach_threadpool",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle llama_numa_init = LlamaBindings.bind("llama_numa_init", FunctionDescriptor.ofVoid(JAVA_INT));
    
    public static final MethodHandle ggml_backend_dev_count = ggml("ggml_backend_dev_count", FunctionDescriptor.of(JAVA_LONG));
    public static final MethodHandle ggml_backend_dev_get = ggml("ggml_backend_dev_get", FunctionDescriptor.of(ADDRESS, JAVA_LONG));
    public static final MethodHandle ggml_backend_dev_name = ggml("ggml_backend_dev_name", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle ggml_backend_dev_description = ggml("ggml_backend_dev_description", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle ggml_backend_dev_memory = ggml("ggml_backend_dev_memory", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle ggml_backend_dev_type = ggml("ggml_backend_dev_type", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle ggml_backend_dev_buffer_type = ggml("ggml_backend_dev_buffer_type", FunctionDescriptor.of(ADDRESS, ADDRESS));
    private static final MethodHandle ggml_backend_reg_by_name = ggml("ggml_backend_reg_by_name", FunctionDescriptor.of(ADDRESS, ADDRESS));
    private static final MethodHandle ggml_backend_reg_get_proc_address = ggml("ggml_backend_reg_get_proc_address", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle ggml_backend_register = ggml("ggml_backend_register", FunctionDescriptor.ofVoid(ADDRESS));
    
    private BackendBindings() {}
    
    static MethodHandle ggml(String function, FunctionDescriptor descriptor) {
        return LINKER.downcallHandle(ggmlAddress(function), descriptor);
    }
    
    static MemorySegment ggmlAddress(String function) {
        // Windows does not search the ggml libraries through llama.dll, but llama.dll has already loaded them
        return LOOKUP.find(function)
                .or(() -> library("ggml").find(function))
                .or(() -> library("ggml-base").find(function))
                .orElseThrow(() -> new IllegalStateException(function + " not found in the loaded llama library"));
    }
    
    private static SymbolLookup library(String name) {
        try {
            return SymbolLookup.libraryLookup(System.mapLibraryName(name), Arena.global());
        } catch (IllegalArgumentException e) {
            return function -> Optional.empty();
        }
    }
    
    /**
     * Get a function that only one backend has, or null. The CPU backend can be a library of its own.
     */
    private static MethodHandle backendFunction(String backend, String function, FunctionDescriptor descriptor) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment registry = (MemorySegment) ggml_backend_reg_by_name.invoke(arena.allocateFrom(backend));
            if (registry.address() == 0) return null;
            MemorySegment address = (MemorySegment) ggml_backend_reg_get_proc_address.invoke(registry, arena.allocateFrom(function));
            return address.address() == 0 ? null : LINKER.downcallHandle(address, descriptor);
        }
    }
    
    /**
     * Place threads for several memory nodes. Affects the whole program, and only the first call counts, so
     * call it before loading a model.
     */
    public static void initNuma(NumaStrategy strategy) {
        try {
            llama_numa_init.invoke(strategy.getValue());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to set up NUMA", t);
        }
    }
    
    /**
     * Register the devices of a llama.cpp RPC server.
     *
     * @return whether the server answered
     */
    public static boolean addRpcServer(String endpoint) {
        try (Arena arena = Arena.ofConfined()) {
            MethodHandle addServer = backendFunction("RPC", "ggml_backend_rpc_add_server", FunctionDescriptor.of(ADDRESS, ADDRESS));
            if (addServer == null) throw new UnsupportedOperationException("The loaded llama library was built without RPC");
            MemorySegment registry = (MemorySegment) addServer.invoke(arena.allocateFrom(endpoint));
            if (registry.address() == 0) return false;
            ggml_backend_register.invoke(registry);
            return true;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to add RPC server " + endpoint, t);
        }
    }
    
    /**
     * Start CPU threads. Free them with {@link #freeThreadPool} after the contexts that use them.
     */
    public static MemorySegment newThreadPool(ThreadPlacement placement, int threads) {
        if (threads < 1 || threads > ThreadPlacement.MAX_CORES) throw new IllegalArgumentException("Invalid number of threads: " + threads);
        try (Arena arena = Arena.ofConfined()) {
            // ggml_threadpool_params: bool cpumask[512], int n_threads, enum prio, uint32_t poll, bool strict_cpu, bool paused
            MemorySegment params = arena.allocate(ThreadPlacement.MAX_CORES + 16, 4);
            for (int core : placement.cores()) params.set(JAVA_BOOLEAN, core, true);
            params.set(JAVA_INT, ThreadPlacement.MAX_CORES, threads);
            params.set(JAVA_INT, ThreadPlacement.MAX_CORES + 4, placement.priority().getValue());
            params.set(JAVA_INT, ThreadPlacement.MAX_CORES + 8, placement.polling());
            params.set(JAVA_BOOLEAN, ThreadPlacement.MAX_CORES + 12, placement.pinned());
            
            MethodHandle create = backendFunction("CPU", "ggml_threadpool_new", FunctionDescriptor.of(ADDRESS, ADDRESS));
            if (create == null) throw new UnsupportedOperationException("The loaded CPU backend has no thread pools");
            return (MemorySegment) create.invoke(params);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to start threads", t);
        }
    }
    
    public static void freeThreadPool(MemorySegment pool) {
        try {
            backendFunction("CPU", "ggml_threadpool_free", FunctionDescriptor.ofVoid(ADDRESS)).invoke(pool);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to stop threads", t);
        }
    }
}
