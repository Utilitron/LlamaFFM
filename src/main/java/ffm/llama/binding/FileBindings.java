package ffm.llama.binding;

import ffm.llama.utils.NativeCalls;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.util.List;
import java.util.Set;

import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for writing, quantizing and splitting model files.
 */
public final class FileBindings {
    
    /**
     * Layout of llama_model_quantize_params. All builds so far only added fields at the end. Older ones fill and read
     * the first {@link #QUANTIZE_PARAMS_SIZE} bytes.
     */
    public static final StructLayout QUANTIZE_PARAMS_LAYOUT = MemoryLayout.structLayout(
            JAVA_INT.withName("nthread"),
            JAVA_INT.withName("ftype"),
            JAVA_INT.withName("output_tensor_type"),
            JAVA_INT.withName("token_embedding_type"),
            JAVA_BOOLEAN.withName("allow_requantize"),
            JAVA_BOOLEAN.withName("quantize_output_tensor"),
            JAVA_BOOLEAN.withName("only_copy"),
            JAVA_BOOLEAN.withName("pure"),
            JAVA_BOOLEAN.withName("keep_split"),
            JAVA_BOOLEAN.withName("dry_run"),
            MemoryLayout.paddingLayout(2),
            ADDRESS.withName("imatrix"),
            ADDRESS.withName("kv_overrides"),
            ADDRESS.withName("tt_overrides"),
            ADDRESS.withName("prune_layers"),
            JAVA_LONG.withName("max_buf_size"),
            ADDRESS.withName("activations"),
            ADDRESS.withName("statistics"),
            ADDRESS.withName("stats_schema"),
            JAVA_FLOAT.withName("target_bpw"),
            MemoryLayout.paddingLayout(4),
            JAVA_LONG.withName("target_size"),
            ADDRESS.withName("state_file"),
            ADDRESS.withName("target_exclude"),
            ADDRESS.withName("abort_callback"),
            ADDRESS.withName("abort_callback_data"),
            ADDRESS.withName("dkl_probes")
    ).withName("llama_model_quantize_params");
    
    /** Layout for llama_model_imatrix_data */
    public static final StructLayout IMATRIX_DATA_LAYOUT = MemoryLayout.structLayout(
            ADDRESS.withName("name"), ADDRESS.withName("data"), JAVA_LONG.withName("size")).withName("llama_model_imatrix_data");
    
    /** Layout for llama_model_tensor_override */
    public static final StructLayout TENSOR_OVERRIDE_LAYOUT = MemoryLayout.structLayout(
            ADDRESS.withName("pattern"), JAVA_INT.withName("type"), MemoryLayout.paddingLayout(4)).withName("llama_model_tensor_override");
    
    private static final byte SENTINEL = (byte) 0xA5;
    private static final long PROBE_SIZE = 4096;
    
    private static final MethodHandle llama_model_quantize_default_params = LlamaBindings.bindUnchecked("llama_model_quantize_default_params",
            // Any struct above 16 bytes is written to memory that the caller provides, whatever its fields are
            FunctionDescriptor.of(MemoryLayout.structLayout(MemoryLayout.sequenceLayout(PROBE_SIZE / 8, JAVA_LONG))));
    public static final MethodHandle llama_model_quantize = LlamaBindings.bind("llama_model_quantize",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle llama_model_save_to_file = LlamaBindings.bind("llama_model_save_to_file",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
    public static final MethodHandle llama_model_load_from_file_ptr = LlamaBindings.bind("llama_model_load_from_file_ptr",
            FunctionDescriptor.of(ADDRESS, ADDRESS, LlamaBindings.MODEL_PARAMS_LAYOUT));
    public static final MethodHandle llama_split_path = LlamaBindings.bind("llama_split_path",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_INT, JAVA_INT));
    public static final MethodHandle llama_split_prefix = LlamaBindings.bind("llama_split_prefix",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_INT, JAVA_INT));
    private static final MethodHandle ggml_type_name = BackendBindings.ggml("ggml_type_name", FunctionDescriptor.of(ADDRESS, JAVA_INT));
    
    /** Size of llama_model_quantize_params in the loaded library */
    public static final long QUANTIZE_PARAMS_SIZE;
    
    /** Number of tensor types in the loaded library. llama.cpp uses it for "no type" */
    public static final int NO_TYPE;
    
    static {
        LlamaBindings.requireSameFields(QUANTIZE_PARAMS_LAYOUT, IMATRIX_DATA_LAYOUT, TENSOR_OVERRIDE_LAYOUT);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment probe = arena.allocate(PROBE_SIZE, 8);
            quantizeDefaults(probe);
            long size = PROBE_SIZE;
            while (size > 0 && probe.get(JAVA_BYTE, size - 1) == SENTINEL) size--;
            QUANTIZE_PARAMS_SIZE = size;
            NO_TYPE = probe.get(JAVA_INT, QUANTIZE_PARAMS_LAYOUT.byteOffset(MemoryLayout.PathElement.groupElement("output_tensor_type")));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the quantization settings of the loaded llama.cpp build", t, IllegalStateException::new);
        }
    }
    
    private FileBindings() {}
    
    private static void quantizeDefaults(MemorySegment target) throws Throwable {
        target.fill(SENTINEL);
        MemorySegment ignored = (MemorySegment) llama_model_quantize_default_params.invoke((SegmentAllocator) (size, alignment) -> target);
    }
    
    /** Get llama.cpp's default quantization settings */
    public static MemorySegment newQuantizeParams(Arena arena) throws Throwable {
        MemorySegment params = arena.allocate(PROBE_SIZE, 8);
        quantizeDefaults(params);
        return params;
    }
    
    public static boolean hasQuantizeField(String name) {
        return QUANTIZE_PARAMS_LAYOUT.byteOffset(MemoryLayout.PathElement.groupElement(name)) < QUANTIZE_PARAMS_SIZE;
    }
    
    /**
     * @throws UnsupportedOperationException if the loaded build does not have the setting
     */
    public static void setQuantizeField(MemorySegment params, String name, Object value) {
        if (!hasQuantizeField(name)) {
            throw new UnsupportedOperationException("The loaded llama.cpp build does not support the quantization setting " + name);
        }
        VarHandle field = QUANTIZE_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement(name));
        field.set(params, 0L, value);
    }
    
    /** Whether the loaded build knows a ggml_type */
    public static boolean hasTensorType(int type) throws Throwable {
        // llama.cpp reads past the end of its table for other numbers
        return type < NO_TYPE && ((MemorySegment) ggml_type_name.invoke(type)).address() != 0;
    }
    
    /**
     * Whether the loaded build can save a model of this architecture. It ends the program if it cannot, and has no
     * function to ask.
     */
    public static boolean canSave(String architecture) {
        if (NOT_SAVED.contains(architecture)) return false;
        if (architecture.equals("apertus")) return hasQuantizeField("dkl_probes");
        return LlamaBindings.has("llama_process") || !NOT_SAVED_BY_OLD_BUILDS.contains(architecture);
    }
    
    // From llama_arch_supports_save in llama-arch.cpp
    private static final Set<String> NOT_SAVED = Set.of("sensenova_u1", "gemma3n", "bitnet", "t5", "cohere_asr_v2", "step35",
            "clef", "clef-omni", "clef2", "nemochonk", "glm-loop", "inkling2_loop", "vllm-decision2");
    
    // Builds before b11320 refuse at most these as well
    private static final Set<String> NOT_SAVED_BY_OLD_BUILDS = Set.copyOf(List.of("plamo3", "gemma3", "cohere2", "cohere2moe", "olmo2",
            "muse-glimmer", "exaone-moe", "afmoe", "laguna", "mimo2", "mellum", "dots3note", "granite_swa"));
}
