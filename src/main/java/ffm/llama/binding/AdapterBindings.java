package ffm.llama.binding;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for LoRA adapters and control vectors.
 */
public final class AdapterBindings {
    
    private static final StructLayout GGUF_INIT_PARAMS_LAYOUT = MemoryLayout.structLayout(
            JAVA_BOOLEAN.withName("no_alloc"), MemoryLayout.paddingLayout(7), ADDRESS.withName("ctx")).withName("gguf_init_params");
    
    public static final MethodHandle llama_adapter_lora_init = LlamaBindings.bind("llama_adapter_lora_init",
            FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle llama_adapter_meta_count = LlamaBindings.bind("llama_adapter_meta_count",
            FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle llama_adapter_meta_key_by_index = LlamaBindings.bind("llama_adapter_meta_key_by_index",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, JAVA_LONG));
    public static final MethodHandle llama_adapter_meta_val_str_by_index = LlamaBindings.bind("llama_adapter_meta_val_str_by_index",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, JAVA_LONG));
    public static final MethodHandle llama_adapter_get_alora_n_invocation_tokens = LlamaBindings.bind("llama_adapter_get_alora_n_invocation_tokens",
            FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle llama_adapter_get_alora_invocation_tokens = LlamaBindings.bind("llama_adapter_get_alora_invocation_tokens",
            FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle llama_set_adapters_lora = LlamaBindings.bind("llama_set_adapters_lora",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
    public static final MethodHandle llama_set_adapter_cvec = LlamaBindings.bind("llama_set_adapter_cvec",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT));
    
    private static final MethodHandle gguf_init_from_file = BackendBindings.ggml("gguf_init_from_file",
            FunctionDescriptor.of(ADDRESS, ADDRESS, GGUF_INIT_PARAMS_LAYOUT));
    public static final MethodHandle gguf_free = BackendBindings.ggml("gguf_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle gguf_find_key = BackendBindings.ggml("gguf_find_key", FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS));
    public static final MethodHandle gguf_get_val_str = BackendBindings.ggml("gguf_get_val_str", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle gguf_get_data_offset = BackendBindings.ggml("gguf_get_data_offset", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle gguf_get_n_tensors = BackendBindings.ggml("gguf_get_n_tensors", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle gguf_get_tensor_name = BackendBindings.ggml("gguf_get_tensor_name", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle gguf_get_tensor_offset = BackendBindings.ggml("gguf_get_tensor_offset", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG));
    public static final MethodHandle gguf_get_tensor_size = BackendBindings.ggml("gguf_get_tensor_size", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG));
    public static final MethodHandle gguf_get_tensor_type = BackendBindings.ggml("gguf_get_tensor_type", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
    
    private AdapterBindings() {}
    
    /** Read the description of a GGUF file, without its tensor data. NULL if it is not one */
    public static MemorySegment openGguf(String path) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment params = arena.allocate(GGUF_INIT_PARAMS_LAYOUT);
            params.set(JAVA_BOOLEAN, 0, true);
            return (MemorySegment) gguf_init_from_file.invoke(arena.allocateFrom(path), params);
        }
    }
    
    /** A string in a file's metadata, such as general.architecture, or null if the file has none or cannot be read */
    public static String metadataString(String path, String key) {
        try {
            MemorySegment gguf = openGguf(path);
            if (gguf.address() == 0) return null;
            try (Arena arena = Arena.ofConfined()) {
                long id = (long) gguf_find_key.invoke(gguf, arena.allocateFrom(key));
                // GGUF_TYPE_STRING
                if (id < 0 || (int) TrainingBindings.gguf_get_kv_type.invoke(gguf, id) != 8) return null;
                return ((MemorySegment) gguf_get_val_str.invoke(gguf, id)).reinterpret(Long.MAX_VALUE).getString(0);
            } finally {
                gguf_free.invoke(gguf);
            }
        } catch (Throwable t) {
            return null;
        }
    }
}
