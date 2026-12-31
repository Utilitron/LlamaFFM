package ffm.llama.binding;

import ffm.llama.config.LoadProgress;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.invoke.VarHandle;

/**
 * Complete FFM bindings for llama.cpp with support for:
 * - Model loading and context creation
 * - Tokenization and detokenization
 * - Batch inference (prefill/decode phases)
 * - Sampling and logit processing
 * - Memory and performance telemetry
 * - Offloading configuration
 */
public class LlamaBindings {
    
    // Static field to prevent GC of the native callback stub
    private static MemorySegment LOG_STUB;
    private static volatile boolean loggingEnabled = false;
    
    /**
     * Layout for llama_model_params
     * Controls model loading behavior and initial offloading strategy
     */
    public static final StructLayout MODEL_PARAMS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("devices"),                        // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
            ValueLayout.ADDRESS.withName("tensor_buft_overrides"),          // Writable buffer for overrides, needs at least llama_max_tensor_buft_overrides elements
            ValueLayout.JAVA_INT.withName("n_gpu_layers"),                  // Number of layers to offload to GPU (Tier 0)
            ValueLayout.JAVA_INT.withName("split_mode"),                    // 0=NONE, 1=LAYER, 2=ROW, 3=TENSOR
            ValueLayout.JAVA_INT.withName("load_mode"),                     // How to load the model, see LoadMode (replaces use_mmap/use_mlock/use_direct_io)
            ValueLayout.JAVA_INT.withName("lazy_mode"),                     // On-demand tensor reading: 0=OFF, 1=AUTO, 2=ON
            ValueLayout.JAVA_INT.withName("main_gpu"),                      // Main GPU to use
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            ValueLayout.ADDRESS.withName("tensor_split"),                   // Per-GPU tensor distribution
            ValueLayout.ADDRESS.withName("progress_callback"),              // Progress callback function pointer
            ValueLayout.ADDRESS.withName("progress_callback_user_data"),    // User data for callback
            ValueLayout.ADDRESS.withName("kv_overrides"),                   // Pointer to vector containing overrides
            ValueLayout.JAVA_BYTE.withName("vocab_only"),                   // Only load vocabulary
            ValueLayout.JAVA_BYTE.withName("check_tensors"),                // Validate tensor data
            ValueLayout.JAVA_BYTE.withName("use_extra_bufts"),              // Use extra buffer types (used for weight repacking)
            ValueLayout.JAVA_BYTE.withName("no_host"),                      // Bypass host buffer allowing extra buffers to be used
            ValueLayout.JAVA_BYTE.withName("no_alloc"),                     // Only load metadata and simulate memory allocations
            ValueLayout.JAVA_BYTE.withName("load_mtp"),                     // Whether to load MTP layers
            MemoryLayout.paddingLayout(2)                           // 2 bytes (Alignment)
    ).withByteAlignment(8).withName("llama_model_params");
    /**
     * Layout for llama_model_tensor_buft_override
     * Element of the tensor_buft_overrides array, which ends with an element whose pattern is NULL
     */
    public static final StructLayout TENSOR_BUFT_OVERRIDE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("pattern"),                        // Regular expression, searched for in the tensor names
            ValueLayout.ADDRESS.withName("buft")                            // Buffer type for the tensors that match
    ).withByteAlignment(8).withName("llama_model_tensor_buft_override");
    /**
     * Layout for llama_context_params
     * Controls inference behavior, KV cache, and memory allocation
     */
    public static final StructLayout CONTEXT_PARAMS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("n_ctx"),                         // Context size (max tokens)
            ValueLayout.JAVA_INT.withName("n_batch"),                       // Batch size for prompt processing
            ValueLayout.JAVA_INT.withName("n_ubatch"),                      // Physical batch size
            ValueLayout.JAVA_INT.withName("n_seq_max"),                     // Max sequences (for parallel decoding)
            ValueLayout.JAVA_INT.withName("n_rs_seq"),                      // [EXPERIMENTAL] Recurrent-state snapshots per sequence for rollback
            ValueLayout.JAVA_INT.withName("n_outputs_max"),                 // Max outputs in a ubatch (0 = n_batch)
            ValueLayout.JAVA_INT.withName("n_outputs_max_per_seq"),         // Max outputs per sequence (0 = n_outputs_max)
            ValueLayout.JAVA_INT.withName("n_threads"),                     // Number of CPU threads
            ValueLayout.JAVA_INT.withName("n_threads_batch"),               // Threads for batch processing
            ValueLayout.JAVA_INT.withName("ctx_type"),                      // Context type: 0=DEFAULT, 1=MTP
            ValueLayout.JAVA_INT.withName("rope_scaling_type"),             // RoPE scaling type
            ValueLayout.JAVA_INT.withName("pooling_type"),                  // Pooling type for embeddings
            ValueLayout.JAVA_INT.withName("attention_type"),                // Attention implementation
            ValueLayout.JAVA_INT.withName("flash_attn_type"),               // When to enable Flash Attention
            ValueLayout.JAVA_FLOAT.withName("rope_freq_base"),              // RoPE frequency base
            ValueLayout.JAVA_FLOAT.withName("rope_freq_scale"),             // RoPE frequency scale
            ValueLayout.JAVA_FLOAT.withName("yarn_ext_factor"),             // YaRN extrapolation factor
            ValueLayout.JAVA_FLOAT.withName("yarn_attn_factor"),            // YaRN attention factor
            ValueLayout.JAVA_FLOAT.withName("yarn_beta_fast"),              // YaRN beta fast
            ValueLayout.JAVA_FLOAT.withName("yarn_beta_slow"),              // YaRN beta slow
            ValueLayout.JAVA_INT.withName("yarn_orig_ctx"),                 // YaRN original context
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            ValueLayout.ADDRESS.withName("cb_eval"),                        // Eval callback
            ValueLayout.ADDRESS.withName("cb_eval_user_data"),              // User data for eval callback
            ValueLayout.JAVA_INT.withName("type_k"),                        // KV cache data type for K
            ValueLayout.JAVA_INT.withName("type_v"),                        // KV cache data type for V
            ValueLayout.JAVA_INT.withName("type_act"),                      // [EXPERIMENTAL] Data type for activations
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            ValueLayout.JAVA_LONG.withName("moe_cache_size"),               // [EXPERIMENTAL] Device cache in bytes for MoE experts kept in host memory
            ValueLayout.JAVA_FLOAT.withName("moe_cache_cpu_share"),         // [EXPERIMENTAL] Share of MoE cache misses computed on the CPU
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            ValueLayout.ADDRESS.withName("kv_offload_dir"),                 // [EXPERIMENTAL] Directory for a file-backed KV store (Linux and macOS)
            ValueLayout.ADDRESS.withName("abort_callback"),                 // Abort callback: returns true, execution of llama_decode() will be aborted
            ValueLayout.ADDRESS.withName("abort_callback_data"),            // Currently works only with CPU execution
            ValueLayout.JAVA_BYTE.withName("embeddings"),                   // Generate embeddings only
            ValueLayout.JAVA_BYTE.withName("offload_kqv"),                  // Offload KQV to GPU
            ValueLayout.JAVA_BYTE.withName("no_perf"),                      // Measure performance timings
            ValueLayout.JAVA_BYTE.withName("op_offload"),                   // Offload host tensor operations to device
            ValueLayout.JAVA_BYTE.withName("swa_full"),                     // Use full-size SWA cache
            ValueLayout.JAVA_BYTE.withName("kv_unified"),                   // Use a unified buffer across the input sequences when computing the attention
            MemoryLayout.paddingLayout(2),                          // 2 bytes (Alignment)
            ValueLayout.ADDRESS.withName("samplers"),                       // [EXPERIMENTAL]
            ValueLayout.JAVA_LONG.withName("n_samplers"),                   // Number of entries in samplers (the caller keeps the sampler chains alive)
            ValueLayout.ADDRESS.withName("ctx_other")                       // Source/target/parent context
    ).withByteAlignment(8).withName("llama_context_params");
    /**
     * Layout for llama_model_kv_override. The value is a union, which starts at {@link #KV_OVERRIDE_VALUE_OFFSET}
     */
    public static final StructLayout KV_OVERRIDE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("tag"),                           // 0=INT, 1=FLOAT, 2=BOOL, 3=STR
            MemoryLayout.sequenceLayout(128, ValueLayout.JAVA_BYTE).withName("key"),
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            MemoryLayout.sequenceLayout(16, ValueLayout.JAVA_LONG).withName("value")
    ).withByteAlignment(8).withName("llama_model_kv_override");
    public static final long KV_OVERRIDE_KEY_OFFSET = 4;
    public static final long KV_OVERRIDE_VALUE_OFFSET = 136;
    /**
     * Layout for llama_batch
     * Used for efficient batch processing during prefill and decode
     */
    public static final StructLayout BATCH_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("n_tokens"),                      // Number of tokens in batch
            MemoryLayout.paddingLayout(4),                          // 4 bytes (Alignment)
            ValueLayout.ADDRESS.withName("token"),                          // Token IDs (int32_t*)
            ValueLayout.ADDRESS.withName("embd"),                           // Embeddings (float*)
            ValueLayout.ADDRESS.withName("pos"),                            // Positions (llama_pos*)
            ValueLayout.ADDRESS.withName("n_seq_id"),                       // Number of sequence IDs per token
            ValueLayout.ADDRESS.withName("seq_id"),                         // Sequence IDs (llama_seq_id**)
            ValueLayout.ADDRESS.withName("logits")                          // Whether to compute logits (int8_t*)
    ).withByteAlignment(8).withName("llama_batch");
    /**
     * Layout for llama_sampler_chain_params
     */
    public static final StructLayout SAMPLER_CHAIN_PARAMS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_BYTE.withName("no_perf")                       // Whether to measure performance
    ).withByteAlignment(1).withName("llama_sampler_chain_params");
    /**
     * Layout for llama_chat_message
     * Used to hold the formatted prompt.
     */
    public static final StructLayout CHAT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("role"),
            ValueLayout.ADDRESS.withName("content")
    ).withByteAlignment(8).withName("llama_chat_message");
    
    /**
     * Layout for llama_logit_bias
     */
    public static final StructLayout LOGIT_BIAS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("token"),
            ValueLayout.JAVA_FLOAT.withName("bias")                         // Added to the token's logit
    ).withByteAlignment(4).withName("llama_logit_bias");
    
    /**
     * Layout for llama_perf_context_data
     * Returned by value from llama_perf_context
     */
    public static final StructLayout PERF_CONTEXT_DATA_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("t_start_ms"),                 // Absolute start time
            ValueLayout.JAVA_DOUBLE.withName("t_load_ms"),                  // Time needed for loading the model
            ValueLayout.JAVA_DOUBLE.withName("t_p_eval_ms"),                // Time needed for processing the prompt
            ValueLayout.JAVA_DOUBLE.withName("t_eval_ms"),                  // Time needed for generating tokens
            ValueLayout.JAVA_INT.withName("n_p_eval"),                      // Number of prompt tokens
            ValueLayout.JAVA_INT.withName("n_eval"),                        // Number of generated tokens
            ValueLayout.JAVA_INT.withName("n_reused"),                      // Number of times a compute graph was reused
            ValueLayout.JAVA_INT.withName("n_reallocs_same"),               // Graph reallocations with an unchanged graph size
            ValueLayout.JAVA_INT.withName("n_reallocs_diff"),               // Graph reallocations with a changed graph size
            MemoryLayout.paddingLayout(4)                           // 4 bytes (Alignment)
    ).withByteAlignment(8).withName("llama_perf_context_data");
    
    // ============================================================================
    // STRUCT LAYOUTS - Critical for proper FFM memory management
    // ============================================================================
    // Model
    public static final VarHandle MODEL_N_GPU_LAYERS = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_gpu_layers"));
    public static final VarHandle MODEL_LOAD_MODE = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("load_mode"));
    public static final VarHandle MODEL_LAZY_MODE = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("lazy_mode"));
    public static final VarHandle MODEL_PROGRESS_CALLBACK = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("progress_callback"));
    public static final VarHandle MODEL_KV_OVERRIDES = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("kv_overrides"));
    public static final VarHandle MODEL_CHECK_TENSORS = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("check_tensors"));
    public static final VarHandle MODEL_USE_EXTRA_BUFTS = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("use_extra_bufts"));
    public static final VarHandle MODEL_NO_HOST = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("no_host"));
    public static final VarHandle MODEL_TENSOR_BUFT_OVERRIDES = MODEL_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("tensor_buft_overrides"));
    public static final VarHandle TENSOR_BUFT_OVERRIDE_PATTERN = TENSOR_BUFT_OVERRIDE_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("pattern"));
    public static final VarHandle TENSOR_BUFT_OVERRIDE_BUFT = TENSOR_BUFT_OVERRIDE_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("buft"));
    
    // ============================================================================
    // CACHED VARHANDLES - Context Params
    // ============================================================================
    // Context
    public static final VarHandle CONTEXT_N_CTX = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_ctx"));
    public static final VarHandle CONTEXT_N_BATCH = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_batch"));
    
    // ============================================================================
    // CACHED VARHANDLES
    // ============================================================================
    public static final VarHandle CONTEXT_N_UBATCH = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_ubatch"));
    public static final VarHandle CONTEXT_N_THREADS = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_threads"));
    public static final VarHandle CONTEXT_N_THREADS_BATCH = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_threads_batch"));
    public static final VarHandle CONTEXT_OFFLOAD_KQV = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("offload_kqv"));
    public static final VarHandle CONTEXT_FLASH_ATTN_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("flash_attn_type"));
    public static final VarHandle CONTEXT_NO_PERF = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("no_perf"));
    public static final VarHandle CONTEXT_EMBEDDINGS = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("embeddings"));
    public static final VarHandle CONTEXT_K_CACHE_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("type_k"));
    public static final VarHandle CONTEXT_V_CACHE_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("type_v"));
    public static final VarHandle CONTEXT_MOE_CACHE_SIZE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("moe_cache_size"));
    public static final VarHandle CONTEXT_MOE_CACHE_CPU_SHARE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("moe_cache_cpu_share"));
    public static final VarHandle CONTEXT_N_SEQ_MAX = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_seq_max"));
    public static final VarHandle CONTEXT_ROPE_SCALING_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("rope_scaling_type"));
    public static final VarHandle CONTEXT_ROPE_FREQ_BASE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("rope_freq_base"));
    public static final VarHandle CONTEXT_ROPE_FREQ_SCALE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("rope_freq_scale"));
    public static final VarHandle CONTEXT_YARN_EXT_FACTOR = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("yarn_ext_factor"));
    public static final VarHandle CONTEXT_YARN_ATTN_FACTOR = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("yarn_attn_factor"));
    public static final VarHandle CONTEXT_YARN_BETA_FAST = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("yarn_beta_fast"));
    public static final VarHandle CONTEXT_YARN_BETA_SLOW = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("yarn_beta_slow"));
    public static final VarHandle CONTEXT_YARN_ORIG_CTX = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("yarn_orig_ctx"));
    public static final VarHandle CONTEXT_POOLING_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("pooling_type"));
    public static final VarHandle CONTEXT_ATTENTION_TYPE = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("attention_type"));
    public static final VarHandle CONTEXT_TYPE_ACT = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("type_act"));
    public static final VarHandle CONTEXT_KV_OFFLOAD_DIR = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("kv_offload_dir"));
    public static final VarHandle CONTEXT_SWA_FULL = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("swa_full"));
    public static final VarHandle CONTEXT_KV_UNIFIED = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("kv_unified"));
    public static final VarHandle CONTEXT_OP_OFFLOAD = CONTEXT_PARAMS_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("op_offload"));
    // Batch
    public static final VarHandle BATCH_N_TOKENS = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_tokens"));
    public static final VarHandle BATCH_TOKEN = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("token"));
    public static final VarHandle BATCH_POS = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("pos"));
    public static final VarHandle BATCH_N_SEQ_ID = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("n_seq_id"));
    public static final VarHandle BATCH_SEQ_ID = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("seq_id"));
    public static final VarHandle BATCH_LOGITS = BATCH_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("logits"));
    public static final MethodHandle llama_backend_init;
    public static final MethodHandle llama_backend_free;
    public static final MethodHandle llama_model_default_params;
    public static final MethodHandle llama_context_default_params;
    public static final MethodHandle llama_sampler_chain_default_params;
    
    // ============================================================================
    // CORE LIFECYCLE FUNCTIONS
    // ============================================================================
    public static final MethodHandle llama_model_load_from_file;
    public static final MethodHandle llama_model_free;
    public static final MethodHandle llama_init_from_model;
    public static final MethodHandle llama_free;
    public static final MethodHandle llama_model_get_vocab;
    public static final MethodHandle llama_vocab_n_tokens;
    public static final MethodHandle llama_vocab_bos;
    public static final MethodHandle llama_vocab_eos;
    public static final MethodHandle llama_vocab_eot;
    public static final MethodHandle llama_vocab_is_eog;
    public static final MethodHandle llama_vocab_get_attr;
    
    // ============================================================================
    // VOCAB
    // ============================================================================
    public static final MethodHandle llama_vocab_nl;
    public static final MethodHandle llama_model_n_ctx_train;
    public static final MethodHandle llama_model_n_embd;
    public static final MethodHandle llama_model_n_layer;
    public static final MethodHandle llama_model_desc;
    public static final MethodHandle llama_model_size;
    
    // ============================================================================
    // MODEL INTROSPECTION
    // ============================================================================
    public static final MethodHandle llama_model_n_params;
    public static final MethodHandle llama_tokenize;
    public static final MethodHandle llama_token_to_piece;
    public static final MethodHandle llama_detokenize;
    public static final MethodHandle llama_batch_get_one;
    public static final MethodHandle llama_batch_init;
    
    // ============================================================================
    // TOKENIZATION - Text processing
    // ============================================================================
    public static final MethodHandle llama_batch_free;
    public static final MethodHandle llama_decode;
    public static final MethodHandle llama_get_logits;
    
    // ============================================================================
    // BATCH PROCESSING - For efficient prefill/decode phases
    // ============================================================================
    public static final MethodHandle llama_get_logits_ith;
    public static final MethodHandle llama_get_embeddings;
    public static final MethodHandle llama_get_embeddings_ith;
    public static final MethodHandle llama_get_embeddings_seq;
    public static final MethodHandle llama_pooling_type;
    public static final MethodHandle llama_sampler_chain_init;
    public static final MethodHandle llama_sampler_chain_add;
    public static final MethodHandle llama_sampler_init_greedy;
    public static final MethodHandle llama_sampler_init_dist;
    public static final MethodHandle llama_sampler_init_top_k;
    
    // ============================================================================
    // SAMPLING - Token generation
    // ============================================================================
    public static final MethodHandle llama_sampler_init_top_p;
    public static final MethodHandle llama_sampler_init_min_p;
    public static final MethodHandle llama_sampler_init_temp;
    public static final MethodHandle llama_sampler_sample;
    public static final MethodHandle llama_sampler_free;
    public static final MethodHandle llama_sampler_init_grammar;
    public static final MethodHandle llama_sampler_init_typical;
    public static final MethodHandle llama_sampler_init_temp_ext;
    public static final MethodHandle llama_sampler_init_xtc;
    public static final MethodHandle llama_sampler_init_top_n_sigma;
    public static final MethodHandle llama_sampler_init_mirostat;
    public static final MethodHandle llama_sampler_init_mirostat_v2;
    public static final MethodHandle llama_sampler_init_grammar_lazy_patterns;
    public static final MethodHandle llama_sampler_init_penalties;
    public static final MethodHandle llama_sampler_init_dry;
    public static final MethodHandle llama_sampler_init_adaptive_p;
    public static final MethodHandle llama_sampler_init_logit_bias;
    public static final MethodHandle llama_sampler_init_infill;
    public static final MethodHandle llama_sampler_accept;
    public static final MethodHandle llama_sampler_reset;
    public static final MethodHandle llama_vocab_get_suppress_tokens;
    public static final MethodHandle llama_get_memory;
    public static final MethodHandle llama_memory_clear;
    public static final MethodHandle llama_memory_seq_rm;
    public static final MethodHandle llama_memory_seq_cp;
    public static final MethodHandle llama_memory_seq_keep;
    
    // ============================================================================
    // KV CACHE MANAGEMENT
    // ============================================================================
    public static final MethodHandle llama_memory_seq_add;
    public static final MethodHandle llama_memory_seq_div;
    public static final MethodHandle llama_memory_seq_pos_max;
    public static final MethodHandle llama_memory_can_shift;
    public static final MethodHandle llama_state_get_size;
    public static final MethodHandle llama_state_get_data;
    public static final MethodHandle llama_state_set_data;
    public static final MethodHandle llama_state_seq_get_size;
    public static final MethodHandle llama_state_seq_get_data;
    
    // ============================================================================
    // STATE MANAGEMENT - For persistence and offloading
    // ============================================================================
    public static final MethodHandle llama_state_seq_set_data;
    public static final MethodHandle llama_state_seq_save_file;
    public static final MethodHandle llama_state_seq_load_file;
    
    // ============================================================================
    // PERFORMANCE TELEMETRY - For monitoring offloading efficiency
    // ============================================================================
    public static final MethodHandle llama_perf_context;
    public static final MethodHandle llama_perf_context_print;
    public static final MethodHandle llama_perf_context_reset;
    public static final MethodHandle llama_perf_sampler_print;
    public static final MethodHandle llama_perf_sampler_reset;
    
    // Lives in libggml-base, so it is null where dependencies are not searched for symbols (e.g. Windows)
    private static final MethodHandle ggml_type_name;
    
    // ============================================================================
    // MODEL, VOCAB AND LIBRARY INFORMATION
    // ============================================================================
    public static final MethodHandle llama_model_n_embd_inp;
    public static final MethodHandle llama_model_n_embd_out;
    public static final MethodHandle llama_model_n_layer_nextn;
    public static final MethodHandle llama_model_n_layer_swa;
    public static final MethodHandle llama_model_n_head;
    public static final MethodHandle llama_model_n_head_kv;
    public static final MethodHandle llama_model_n_swa;
    public static final MethodHandle llama_model_ftype;
    public static final MethodHandle llama_model_meta_count;
    public static final MethodHandle llama_model_decoder_start_token;
    public static final MethodHandle llama_model_has_encoder;
    public static final MethodHandle llama_model_has_decoder;
    public static final MethodHandle llama_model_is_recurrent;
    public static final MethodHandle llama_model_is_hybrid;
    public static final MethodHandle llama_model_is_diffusion;
    public static final MethodHandle llama_model_rope_freq_scale_train;
    public static final MethodHandle llama_model_meta_val_str;
    public static final MethodHandle llama_model_meta_key_by_index;
    public static final MethodHandle llama_model_meta_val_str_by_index;
    public static final MethodHandle llama_ftype_name;
    public static final MethodHandle llama_vocab_sep;
    public static final MethodHandle llama_vocab_pad;
    public static final MethodHandle llama_vocab_mask;
    public static final MethodHandle llama_vocab_fim_pre;
    public static final MethodHandle llama_vocab_fim_suf;
    public static final MethodHandle llama_vocab_fim_mid;
    public static final MethodHandle llama_vocab_fim_pad;
    public static final MethodHandle llama_vocab_fim_rep;
    public static final MethodHandle llama_vocab_fim_sep;
    public static final MethodHandle llama_vocab_get_add_bos;
    public static final MethodHandle llama_vocab_get_add_eos;
    public static final MethodHandle llama_vocab_get_add_sep;
    public static final MethodHandle llama_vocab_get_score;
    public static final MethodHandle llama_vocab_is_control;
    public static final MethodHandle llama_version;
    public static final MethodHandle llama_print_system_info;
    public static final MethodHandle llama_max_devices;
    public static final MethodHandle llama_max_parallel_sequences;
    public static final MethodHandle llama_supports_mmap;
    public static final MethodHandle llama_supports_mlock;
    public static final MethodHandle llama_supports_gpu_offload;
    public static final MethodHandle llama_supports_rpc;
    
    // ============================================================================
    // CHAT TEMPLATE
    // ============================================================================
    public static final MethodHandle llama_model_chat_template;
    public static final MethodHandle llama_chat_apply_template;
    
    // ============================================================================
    // INITIALIZATION - Bind all native functions
    // ============================================================================
    
    private static final Linker linker;
    private static final SymbolLookup lookup;
    
    static {
        try {
            // Safe one-time native loading
            LlamaLoader.load();
            
            linker = Linker.nativeLinker();
            lookup = SymbolLookup.loaderLookup();
            
            // Refuse a library whose parameter structs differ from the layouts above
            StructLayoutCheck.verify(linker, lookup);
            
            // Install logger after native library is available
            installLogCallback();
            
            LlamaLoader.loadBackends();
            
        } catch (Throwable t) {
            throw new RuntimeException("Failed to initialize native llama bindings", t);
        }
    }
    
    static {
        try {
            // Core Lifecycle
            llama_backend_init = linker.downcallHandle(
                    lookup.find("llama_backend_init").orElseThrow(),
                    FunctionDescriptor.ofVoid()
            );
            
            llama_backend_free = linker.downcallHandle(
                    lookup.find("llama_backend_free").orElseThrow(),
                    FunctionDescriptor.ofVoid()
            );
            
            // Default parameters - return structs by value
            llama_model_default_params = linker.downcallHandle(
                    lookup.find("llama_model_default_params").orElseThrow(),
                    FunctionDescriptor.of(MODEL_PARAMS_LAYOUT)
            );
            
            llama_context_default_params = linker.downcallHandle(
                    lookup.find("llama_context_default_params").orElseThrow(),
                    FunctionDescriptor.of(CONTEXT_PARAMS_LAYOUT)
            );
            
            llama_sampler_chain_default_params = linker.downcallHandle(
                    lookup.find("llama_sampler_chain_default_params").orElseThrow(),
                    FunctionDescriptor.of(SAMPLER_CHAIN_PARAMS_LAYOUT)
            );
            
            llama_model_load_from_file = linker.downcallHandle(
                    lookup.find("llama_model_load_from_file").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, MODEL_PARAMS_LAYOUT)
            );
            
            llama_model_free = linker.downcallHandle(
                    lookup.find("llama_model_free").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_init_from_model = linker.downcallHandle(
                    lookup.find("llama_init_from_model").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, CONTEXT_PARAMS_LAYOUT)
            );
            
            llama_free = linker.downcallHandle(
                    lookup.find("llama_free").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            // Vocab
            llama_model_get_vocab = linker.downcallHandle(
                    lookup.find("llama_model_get_vocab").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_vocab_n_tokens = linker.downcallHandle(
                    lookup.find("llama_vocab_n_tokens").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_bos = linker.downcallHandle(
                    lookup.find("llama_vocab_bos").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_eos = linker.downcallHandle(
                    lookup.find("llama_vocab_eos").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_attr = linker.downcallHandle(
                    lookup.find("llama_vocab_get_attr").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_is_eog = linker.downcallHandle(
                    lookup.find("llama_vocab_is_eog").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_eot = linker.downcallHandle(
                    lookup.find("llama_vocab_eot").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_nl = linker.downcallHandle(
                    lookup.find("llama_vocab_nl").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            // Model introspection
            llama_model_n_ctx_train = linker.downcallHandle(
                    lookup.find("llama_model_n_ctx_train").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_embd = linker.downcallHandle(
                    lookup.find("llama_model_n_embd").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer = linker.downcallHandle(
                    lookup.find("llama_model_n_layer").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_desc = linker.downcallHandle(
                    lookup.find("llama_model_desc").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_size = linker.downcallHandle(
                    lookup.find("llama_model_size").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_model_n_params = linker.downcallHandle(
                    lookup.find("llama_model_n_params").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            // Tokenization
            llama_tokenize = linker.downcallHandle(
                    lookup.find("llama_tokenize").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_token_to_piece = linker.downcallHandle(
                    lookup.find("llama_token_to_piece").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_detokenize = linker.downcallHandle(
                    lookup.find("llama_detokenize").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_BOOLEAN)
            );
            
            // Batch processing
            llama_batch_get_one = linker.downcallHandle(
                    lookup.find("llama_batch_get_one").orElseThrow(),
                    FunctionDescriptor.of(BATCH_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_batch_init = linker.downcallHandle(
                    lookup.find("llama_batch_init").orElseThrow(),
                    FunctionDescriptor.of(BATCH_LAYOUT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_batch_free = linker.downcallHandle(
                    lookup.find("llama_batch_free").orElseThrow(),
                    FunctionDescriptor.ofVoid(BATCH_LAYOUT)
            );
            
            llama_decode = linker.downcallHandle(
                    lookup.find("llama_decode").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, BATCH_LAYOUT)
            );
            
            llama_get_logits = linker.downcallHandle(
                    lookup.find("llama_get_logits").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_get_logits_ith = linker.downcallHandle(
                    lookup.find("llama_get_logits_ith").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_get_embeddings = linker.downcallHandle(
                    lookup.find("llama_get_embeddings").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_get_embeddings_ith = linker.downcallHandle(
                    lookup.find("llama_get_embeddings_ith").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_get_embeddings_seq = linker.downcallHandle(
                    lookup.find("llama_get_embeddings_seq").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_pooling_type = linker.downcallHandle(
                    lookup.find("llama_pooling_type").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            // Sampling
            llama_sampler_chain_init = linker.downcallHandle(
                    lookup.find("llama_sampler_chain_init").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, SAMPLER_CHAIN_PARAMS_LAYOUT)
            );
            
            llama_sampler_chain_add = linker.downcallHandle(
                    lookup.find("llama_sampler_chain_add").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_greedy = linker.downcallHandle(
                    lookup.find("llama_sampler_init_greedy").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_dist = linker.downcallHandle(
                    lookup.find("llama_sampler_init_dist").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_k = linker.downcallHandle(
                    lookup.find("llama_sampler_init_top_k").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_p = linker.downcallHandle(
                    lookup.find("llama_sampler_init_top_p").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_min_p = linker.downcallHandle(
                    lookup.find("llama_sampler_init_min_p").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_temp = linker.downcallHandle(
                    lookup.find("llama_sampler_init_temp").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_sample = linker.downcallHandle(
                    lookup.find("llama_sampler_sample").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_free = linker.downcallHandle(
                    lookup.find("llama_sampler_free").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            // KV cache management
            llama_get_memory = linker.downcallHandle(
                    lookup.find("llama_get_memory").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_memory_clear = linker.downcallHandle(
                    lookup.find("llama_memory_clear").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_memory_seq_rm = linker.downcallHandle(
                    lookup.find("llama_memory_seq_rm").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_cp = linker.downcallHandle(
                    lookup.find("llama_memory_seq_cp").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_keep = linker.downcallHandle(
                    lookup.find("llama_memory_seq_keep").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_add = linker.downcallHandle(
                    lookup.find("llama_memory_seq_add").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_div = linker.downcallHandle(
                    lookup.find("llama_memory_seq_div").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_can_shift = linker.downcallHandle(
                    lookup.find("llama_memory_can_shift").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_memory_seq_pos_max = linker.downcallHandle(
                    lookup.find("llama_memory_seq_pos_max").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            // State management
            llama_state_get_size = linker.downcallHandle(
                    lookup.find("llama_state_get_size").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_state_get_data = linker.downcallHandle(
                    lookup.find("llama_state_get_data").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_set_data = linker.downcallHandle(
                    lookup.find("llama_state_set_data").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_seq_get_size = linker.downcallHandle(
                    lookup.find("llama_state_seq_get_size").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_get_data = linker.downcallHandle(
                    lookup.find("llama_state_seq_get_data").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_set_data = linker.downcallHandle(
                    lookup.find("llama_state_seq_set_data").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_save_file = linker.downcallHandle(
                    lookup.find("llama_state_seq_save_file").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_seq_load_file = linker.downcallHandle(
                    lookup.find("llama_state_seq_load_file").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            // Performance telemetry
            llama_perf_context = linker.downcallHandle(
                    lookup.find("llama_perf_context").orElseThrow(),
                    FunctionDescriptor.of(PERF_CONTEXT_DATA_LAYOUT, ValueLayout.ADDRESS)
            );
            
            llama_perf_context_print = linker.downcallHandle(
                    lookup.find("llama_perf_context_print").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_context_reset = linker.downcallHandle(
                    lookup.find("llama_perf_context_reset").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_sampler_print = linker.downcallHandle(
                    lookup.find("llama_perf_sampler_print").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_sampler_reset = linker.downcallHandle(
                    lookup.find("llama_perf_sampler_reset").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            ggml_type_name = lookup.find("ggml_type_name")
                    .map(address -> linker.downcallHandle(address,
                            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)))
                    .orElse(null);
            
            // Grammar Sampler
            llama_sampler_init_grammar = linker.downcallHandle(
                    lookup.find("llama_sampler_init_grammar").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            // Remaining samplers
            llama_sampler_init_typical = linker.downcallHandle(
                    lookup.find("llama_sampler_init_typical").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_temp_ext = linker.downcallHandle(
                    lookup.find("llama_sampler_init_temp_ext").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_xtc = linker.downcallHandle(
                    lookup.find("llama_sampler_init_xtc").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_n_sigma = linker.downcallHandle(
                    lookup.find("llama_sampler_init_top_n_sigma").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_mirostat = linker.downcallHandle(
                    lookup.find("llama_sampler_init_mirostat").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_mirostat_v2 = linker.downcallHandle(
                    lookup.find("llama_sampler_init_mirostat_v2").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_grammar_lazy_patterns = linker.downcallHandle(
                    lookup.find("llama_sampler_init_grammar_lazy_patterns").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_penalties = linker.downcallHandle(
                    lookup.find("llama_sampler_init_penalties").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_dry = linker.downcallHandle(
                    lookup.find("llama_sampler_init_dry").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_adaptive_p = linker.downcallHandle(
                    lookup.find("llama_sampler_init_adaptive_p").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_logit_bias = linker.downcallHandle(
                    lookup.find("llama_sampler_init_logit_bias").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_infill = linker.downcallHandle(
                    lookup.find("llama_sampler_init_infill").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_sampler_accept = linker.downcallHandle(
                    lookup.find("llama_sampler_accept").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_reset = linker.downcallHandle(
                    lookup.find("llama_sampler_reset").orElseThrow(),
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_suppress_tokens = linker.downcallHandle(
                    lookup.find("llama_vocab_get_suppress_tokens").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            // Model, vocab and library information
            llama_model_n_embd_inp = linker.downcallHandle(
                    lookup.find("llama_model_n_embd_inp").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_embd_out = linker.downcallHandle(
                    lookup.find("llama_model_n_embd_out").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer_nextn = linker.downcallHandle(
                    lookup.find("llama_model_n_layer_nextn").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer_swa = linker.downcallHandle(
                    lookup.find("llama_model_n_layer_swa").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_head = linker.downcallHandle(
                    lookup.find("llama_model_n_head").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_head_kv = linker.downcallHandle(
                    lookup.find("llama_model_n_head_kv").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_swa = linker.downcallHandle(
                    lookup.find("llama_model_n_swa").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_ftype = linker.downcallHandle(
                    lookup.find("llama_model_ftype").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_meta_count = linker.downcallHandle(
                    lookup.find("llama_model_meta_count").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_decoder_start_token = linker.downcallHandle(
                    lookup.find("llama_model_decoder_start_token").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_has_encoder = linker.downcallHandle(
                    lookup.find("llama_model_has_encoder").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_has_decoder = linker.downcallHandle(
                    lookup.find("llama_model_has_decoder").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_recurrent = linker.downcallHandle(
                    lookup.find("llama_model_is_recurrent").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_hybrid = linker.downcallHandle(
                    lookup.find("llama_model_is_hybrid").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_diffusion = linker.downcallHandle(
                    lookup.find("llama_model_is_diffusion").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_rope_freq_scale_train = linker.downcallHandle(
                    lookup.find("llama_model_rope_freq_scale_train").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS)
            );
            
            llama_model_meta_val_str = linker.downcallHandle(
                    lookup.find("llama_model_meta_val_str").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_meta_key_by_index = linker.downcallHandle(
                    lookup.find("llama_model_meta_key_by_index").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_meta_val_str_by_index = linker.downcallHandle(
                    lookup.find("llama_model_meta_val_str_by_index").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_ftype_name = linker.downcallHandle(
                    lookup.find("llama_ftype_name").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_sep = linker.downcallHandle(
                    lookup.find("llama_vocab_sep").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_pad = linker.downcallHandle(
                    lookup.find("llama_vocab_pad").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_mask = linker.downcallHandle(
                    lookup.find("llama_vocab_mask").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_pre = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_pre").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_suf = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_suf").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_mid = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_mid").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_pad = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_pad").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_rep = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_rep").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_sep = linker.downcallHandle(
                    lookup.find("llama_vocab_fim_sep").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_bos = linker.downcallHandle(
                    lookup.find("llama_vocab_get_add_bos").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_eos = linker.downcallHandle(
                    lookup.find("llama_vocab_get_add_eos").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_sep = linker.downcallHandle(
                    lookup.find("llama_vocab_get_add_sep").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_score = linker.downcallHandle(
                    lookup.find("llama_vocab_get_score").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_is_control = linker.downcallHandle(
                    lookup.find("llama_vocab_is_control").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_version = linker.downcallHandle(
                    lookup.find("llama_version").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_print_system_info = linker.downcallHandle(
                    lookup.find("llama_print_system_info").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_max_devices = linker.downcallHandle(
                    lookup.find("llama_max_devices").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG)
            );
            
            llama_max_parallel_sequences = linker.downcallHandle(
                    lookup.find("llama_max_parallel_sequences").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG)
            );
            
            llama_supports_mmap = linker.downcallHandle(
                    lookup.find("llama_supports_mmap").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_mlock = linker.downcallHandle(
                    lookup.find("llama_supports_mlock").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_gpu_offload = linker.downcallHandle(
                    lookup.find("llama_supports_gpu_offload").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_rpc = linker.downcallHandle(
                    lookup.find("llama_supports_rpc").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            // Chat Templates
            llama_model_chat_template = linker.downcallHandle(
                    lookup.find("llama_model_chat_template").orElseThrow(),
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_chat_apply_template = linker.downcallHandle(
                    lookup.find("llama_chat_apply_template").orElseThrow(),
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,    // Return: length of result
                            ValueLayout.ADDRESS,     // tmpl (const char *)
                            ValueLayout.ADDRESS,     // chat (const llama_chat_message *)
                            ValueLayout.JAVA_LONG,   // n_msg (size_t)
                            ValueLayout.JAVA_BOOLEAN,// add_ass (bool)
                            ValueLayout.ADDRESS,     // buf (char *)
                            ValueLayout.JAVA_INT     // length (int32_t)
                    )
            );
            
        } catch (Throwable e) {
            throw new RuntimeException("Failed to initialize LlamaBindings", e);
        }
    }
    
    /**
     * Initialize the llama.cpp backend
     * Must be called once before using any other functions
     */
    public static void init() {
        try {
            if (!LlamaLoader.isLoaded()) LlamaLoader.load();
            llama_backend_init.invoke();
        } catch (Throwable t) {
            throw new RuntimeException("Failed to initialize llama backend", t);
        }
    }
    
    /**
     * Free the llama.cpp backend
     * Should be called at shutdown
     */
    public static void free() {
        try {
            llama_backend_free.invoke();
        } catch (Throwable t) {
            throw new RuntimeException("Failed to free llama backend", t);
        }
    }
    
    /**
     * Get the loaded library's name for a ggml tensor type
     *
     * @return the name, "none" for an id the library does not define, or null if it does not expose type names
     */
    public static String typeName(int typeId) {
        if (ggml_type_name == null) return null;
        try {
            MemorySegment name = (MemorySegment) ggml_type_name.invoke(typeId);
            return name.address() == 0L ? "none" : NativeMemoryUtils.readCString(name);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get name of ggml type " + typeId, t);
        }
    }
    
    /**
     * Get the buffer type for tensors kept in RAM (ggml_backend_cpu_buffer_type)
     */
    public static MemorySegment cpuBufferType() {
        String function = "ggml_backend_cpu_buffer_type";
        // Part of libggml-base, which Windows does not search through llama.dll, but llama.dll has already loaded it
        MemorySegment address = lookup.find(function)
                .or(() -> SymbolLookup.libraryLookup(System.mapLibraryName("ggml-base"), Arena.global()).find(function))
                .orElseThrow(() -> new IllegalStateException(function + " not found in the loaded llama library"));
        try {
            return (MemorySegment) linker.downcallHandle(address, FunctionDescriptor.of(ValueLayout.ADDRESS)).invoke();
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get the CPU buffer type", t);
        }
    }
    
    /**
     * Create a native callback for loading progress, which lives as long as the arena
     */
    public static MemorySegment progressCallback(LoadProgress progress, Arena arena) {
        try {
            MethodHandle target = MethodHandles.lookup().findStatic(LlamaBindings.class, "onProgress",
                    MethodType.methodType(boolean.class, LoadProgress.class, float.class, MemorySegment.class));
            return linker.upcallStub(target.bindTo(progress),
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS), arena);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }
    
    private static boolean onProgress(LoadProgress progress, float value, MemorySegment userData) {
        // An exception that leaves an upcall terminates the JVM
        try {
            return progress.update(value);
        } catch (Throwable t) {
            System.err.println("[WARN] Loading stopped, because the progress callback failed: " + t);
            return false;
        }
    }
    
    public static void enableLogging() {
        loggingEnabled = true;
    }
    
    public static void disableLogging() {
        loggingEnabled = false;
    }
    
    private static void installLogCallback() {
        try {
            // Use loaderLookup – the library is already loaded
            SymbolLookup loaderLookup = SymbolLookup.loaderLookup();
            MemorySegment logSetAddr = loaderLookup.find("llama_log_set")
                    .orElseThrow(() -> new RuntimeException("llama_log_set not found"));
            
            MethodHandle logSet = linker.downcallHandle(
                    logSetAddr,
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            MethodHandle logger = MethodHandles.lookup().findStatic(
                    LlamaBindings.class,
                    "logCallback",
                    MethodType.methodType(void.class, int.class, MemorySegment.class, MemorySegment.class)
            );
            
            LOG_STUB = linker.upcallStub(
                    logger,
                    FunctionDescriptor.ofVoid(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.ADDRESS
                    ),
                    Arena.global()
            );
            
            // Install the callback (user_data = NULL)
            logSet.invokeExact(LOG_STUB, MemorySegment.NULL);
            
        } catch (Throwable t) {
            System.err.println("[WARN] Failed to install llama logger: " + t);
            LOG_STUB = null;
        }
    }
    
    private static void logCallback(int level, MemorySegment text, MemorySegment user_data) {
        if (!loggingEnabled) return;  // muted
        
        // An exception that leaves an upcall terminates the JVM
        try {
            System.err.printf("[llama level %d] %s%n", level, NativeMemoryUtils.readCString(text));
        } catch (Throwable t) {
            System.err.println("[WARN] Failed to read llama log message: " + t);
        }
    }
}