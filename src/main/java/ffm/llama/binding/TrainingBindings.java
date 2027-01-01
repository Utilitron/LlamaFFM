package ffm.llama.binding;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for training, and for making a model with new weights.
 */
public final class TrainingBindings {
    
    static {
        LlamaBindings.init();
    }
    
    /** Layout for llama_opt_params */
    public static final StructLayout OPT_PARAMS_LAYOUT = MemoryLayout.structLayout(
            JAVA_INT.withName("n_ctx_train"),
            MemoryLayout.paddingLayout(4),
            ADDRESS.withName("param_filter"),
            ADDRESS.withName("param_filter_ud"),
            ADDRESS.withName("get_opt_pars"),
            ADDRESS.withName("get_opt_pars_ud"),
            JAVA_INT.withName("optimizer_type"),
            MemoryLayout.paddingLayout(4)
    ).withName("llama_opt_params");
    
    /** Layout for ggml_opt_optimizer_params: alpha, beta1, beta2, eps, wd for AdamW, then alpha, wd for SGD */
    public static final SequenceLayout OPTIMIZER_PARAMS_LAYOUT = MemoryLayout.sequenceLayout(7, JAVA_FLOAT);
    
    private static final int GGML_TYPE_I32 = 26;
    private static final int MAX_DIMS = 4;
    /** Of ggml_tensor.ne, after the type and the buffer */
    private static final long SHAPE_OFFSET = 16;
    
    public static final MethodHandle llama_opt_init = LlamaBindings.bind("llama_opt_init",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, OPT_PARAMS_LAYOUT));
    public static final MethodHandle llama_opt_epoch = LlamaBindings.bind("llama_opt_epoch",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS));
    public static final MethodHandle llama_model_init_from_user = LlamaBindings.bind("llama_model_init_from_user",
            FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS, LlamaBindings.MODEL_PARAMS_LAYOUT));
    
    private static final MethodHandle ggml_opt_dataset_init = BackendBindings.ggml("ggml_opt_dataset_init",
            FunctionDescriptor.of(ADDRESS, JAVA_INT, JAVA_INT, JAVA_LONG, JAVA_LONG, JAVA_LONG, JAVA_LONG));
    public static final MethodHandle ggml_opt_dataset_free = BackendBindings.ggml("ggml_opt_dataset_free", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle ggml_opt_dataset_data = BackendBindings.ggml("ggml_opt_dataset_data", FunctionDescriptor.of(ADDRESS, ADDRESS));
    private static final MethodHandle ggml_opt_dataset_labels = BackendBindings.ggml("ggml_opt_dataset_labels", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle ggml_opt_result_init = BackendBindings.ggml("ggml_opt_result_init", FunctionDescriptor.of(ADDRESS));
    public static final MethodHandle ggml_opt_result_free = BackendBindings.ggml("ggml_opt_result_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle ggml_opt_result_reset = BackendBindings.ggml("ggml_opt_result_reset", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle ggml_opt_result_ndata = BackendBindings.ggml("ggml_opt_result_ndata", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
    public static final MethodHandle ggml_opt_result_loss = BackendBindings.ggml("ggml_opt_result_loss", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle ggml_opt_result_accuracy = BackendBindings.ggml("ggml_opt_result_accuracy", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle ggml_get_data = BackendBindings.ggml("ggml_get_data", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle ggml_get_name = BackendBindings.ggml("ggml_get_name", FunctionDescriptor.of(ADDRESS, ADDRESS));
    private static final MethodHandle ggml_nelements = BackendBindings.ggml("ggml_nelements", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    private static final MethodHandle ggml_n_dims = BackendBindings.ggml("ggml_n_dims", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    private static final MethodHandle ggml_nbytes = BackendBindings.ggml("ggml_nbytes", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle ggml_backend_tensor_set = BackendBindings.ggml("ggml_backend_tensor_set",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG));
    public static final MethodHandle gguf_init_empty = BackendBindings.ggml("gguf_init_empty", FunctionDescriptor.of(ADDRESS));
    public static final MethodHandle gguf_find_key = BackendBindings.ggml("gguf_find_key", FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS));
    public static final MethodHandle gguf_get_kv_type = BackendBindings.ggml("gguf_get_kv_type", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
    public static final MethodHandle gguf_set_val_u32 = BackendBindings.ggml("gguf_set_val_u32", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle gguf_get_meta_size = BackendBindings.ggml("gguf_get_meta_size", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle gguf_get_meta_data = BackendBindings.ggml("gguf_get_meta_data", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
    public static final MethodHandle gguf_set_kv = BackendBindings.ggml("gguf_set_kv", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
    
    /** A native function that returns the ggml_opt_optimizer_params that its argument points to */
    public static final MemorySegment CONSTANT_OPTIMIZER_PARAMS = BackendBindings.ggmlAddress("ggml_opt_get_constant_optimizer_params");
    
    /** llama_opt_param_filter_all, which trains every tensor that llama.cpp can */
    public static final MemorySegment FILTER_ALL = LlamaBindings.has("llama_opt_param_filter_all")
            ? LlamaBindings.address("llama_opt_param_filter_all") : MemorySegment.NULL;
    
    private TrainingBindings() {}
    
    /** Make a dataset of {@code count} pieces of {@code tokens} tokens, each with the tokens that follow them */
    public static MemorySegment newDataset(int tokens, long count) throws Throwable {
        return (MemorySegment) ggml_opt_dataset_init.invoke(GGML_TYPE_I32, GGML_TYPE_I32, (long) tokens, (long) tokens, count, 1L);
    }
    
    /** The tokens of all pieces, one after the other */
    public static MemorySegment inputs(MemorySegment dataset, long size) throws Throwable {
        return ((MemorySegment) ggml_get_data.invoke((MemorySegment) ggml_opt_dataset_data.invoke(dataset))).reinterpret(size * 4L);
    }
    
    public static MemorySegment labels(MemorySegment dataset, long size) throws Throwable {
        return ((MemorySegment) ggml_get_data.invoke((MemorySegment) ggml_opt_dataset_labels.invoke(dataset))).reinterpret(size * 4L);
    }
    
    /** Get the dimensions of a tensor, without the ones at the end that are 1 */
    public static long[] shape(MemorySegment tensor) throws Throwable {
        long[] all = tensor.reinterpret(SHAPE_OFFSET + MAX_DIMS * 8).asSlice(SHAPE_OFFSET).toArray(JAVA_LONG);
        long count = 1;
        for (long size : all) count *= size;
        // ggml has no function for the shape, so check that the field is still in the same place
        if (count != (long) ggml_nelements.invoke(tensor)) throw new UnsupportedOperationException("The loaded library has a different ggml_tensor");
        return java.util.Arrays.copyOf(all, (int) ggml_n_dims.invoke(tensor));
    }
    
    public static long byteSize(MemorySegment tensor) throws Throwable {
        return (long) ggml_nbytes.invoke(tensor);
    }
}
