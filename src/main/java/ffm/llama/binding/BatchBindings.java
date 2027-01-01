package ffm.llama.binding;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for running batches. Builds before llama_process only have llama_decode and llama_encode.
 */
public final class BatchBindings {
    
    /** Whether the loaded library has the llama_batch_ext calls, which replace the deprecated llama_batch ones */
    public static final boolean EXTENDED = LlamaBindings.has("llama_process") && LlamaBindings.has("llama_batch_ext_init");
    
    public static final int PROCESS_TYPE_ENCODE = 0;
    public static final int PROCESS_TYPE_DECODE = 1;
    
    public static final MethodHandle llama_batch_ext_init = LlamaBindings.bind("llama_batch_ext_init",
            FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle llama_batch_ext_free = LlamaBindings.bind("llama_batch_ext_free",
            FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle llama_batch_ext_clear = LlamaBindings.bind("llama_batch_ext_clear",
            FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle llama_batch_ext_add_token = LlamaBindings.bind("llama_batch_ext_add_token",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT));
    public static final MethodHandle llama_batch_ext_add_embd = LlamaBindings.bind("llama_batch_ext_add_embd",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, LlamaBindings.EMBD_LAYOUT));
    public static final MethodHandle llama_batch_ext_add_seq = LlamaBindings.bind("llama_batch_ext_add_seq",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_INT, JAVA_INT));
    public static final MethodHandle llama_batch_ext_set_pos = LlamaBindings.bind("llama_batch_ext_set_pos",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_INT, ADDRESS));
    public static final MethodHandle llama_batch_ext_set_output_logits = LlamaBindings.bind("llama_batch_ext_set_output_logits",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_INT, JAVA_BOOLEAN));
    public static final MethodHandle llama_process = LlamaBindings.bind("llama_process",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
    
    public static final MethodHandle llama_encode = LlamaBindings.bind("llama_encode",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, LlamaBindings.BATCH_LAYOUT));
    public static final MethodHandle llama_n_batch = LlamaBindings.bind("llama_n_batch",
            FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle llama_n_ubatch = LlamaBindings.bind("llama_n_ubatch",
            FunctionDescriptor.of(JAVA_INT, ADDRESS));
    
    public static final MethodHandle llama_set_abort_callback = LlamaBindings.bind("llama_set_abort_callback",
            FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle llama_set_n_threads = LlamaBindings.bind("llama_set_n_threads",
            FunctionDescriptor.ofVoid(ADDRESS, JAVA_INT, JAVA_INT));
    public static final MethodHandle llama_set_embeddings = LlamaBindings.bind("llama_set_embeddings",
            FunctionDescriptor.ofVoid(ADDRESS, JAVA_BOOLEAN));
    public static final MethodHandle llama_set_causal_attn = LlamaBindings.bind("llama_set_causal_attn",
            FunctionDescriptor.ofVoid(ADDRESS, JAVA_BOOLEAN));
    public static final MethodHandle llama_synchronize = LlamaBindings.bind("llama_synchronize",
            FunctionDescriptor.ofVoid(ADDRESS));
    
    // Sampling as part of the decode
    public static final MethodHandle llama_set_sampler = LlamaBindings.bind("llama_set_sampler",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_INT, ADDRESS));
    public static final MethodHandle llama_get_sampled_token_ith = LlamaBindings.bind("llama_get_sampled_token_ith",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_probs_ith = LlamaBindings.bind("llama_get_sampled_probs_ith",
            FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_probs_count_ith = LlamaBindings.bind("llama_get_sampled_probs_count_ith",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_logits_ith = LlamaBindings.bind("llama_get_sampled_logits_ith",
            FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_logits_count_ith = LlamaBindings.bind("llama_get_sampled_logits_count_ith",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_candidates_ith = LlamaBindings.bind("llama_get_sampled_candidates_ith",
            FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle llama_get_sampled_candidates_count_ith = LlamaBindings.bind("llama_get_sampled_candidates_count_ith",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    
    private BatchBindings() {}
}
