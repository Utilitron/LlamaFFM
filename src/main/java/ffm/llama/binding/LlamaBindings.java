package ffm.llama.binding;

import ffm.llama.config.LoadProgress;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.invoke.VarHandle;
import java.util.Locale;
import java.util.Optional;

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
    
    private static final Linker linker = Linker.nativeLinker();
    private static final SymbolLookup lookup;
    private static final StructLayouts structs;
    private static final MethodHandle UNSUPPORTED = unsupported();
    
    static {
        try {
            // Safe one-time native loading
            LlamaLoader.load();
            lookup = SymbolLookup.loaderLookup();
            
            // Refuse a library whose parameter structs LlamaFFM cannot tell
            structs = StructLayouts.find(linker, lookup, LlamaLoader.directory());
            
            // Install logger after native library is available
            installLogCallback();
            
            LlamaLoader.loadBackends();
            
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to initialize native llama bindings: " + t.getMessage(), t);
        }
    }
    
    /**
     * Layout for llama_model_params in the loaded library
     * Controls model loading behavior and initial offloading strategy. known-structs.h describes the fields
     */
    public static final StructLayout MODEL_PARAMS_LAYOUT = structs.model();
    /**
     * Layout for llama_context_params in the loaded library
     * Controls inference behavior, KV cache, and memory allocation. known-structs.h describes the fields
     */
    public static final StructLayout CONTEXT_PARAMS_LAYOUT = structs.context();
    
    /**
     * Layout for llama_model_tensor_buft_override
     * Element of the tensor_buft_overrides array, which ends with an element whose pattern is NULL
     */
    public static final StructLayout TENSOR_BUFT_OVERRIDE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("pattern"),                        // Regular expression, searched for in the tensor names
            ValueLayout.ADDRESS.withName("buft")                            // Buffer type for the tensors that match
    ).withByteAlignment(8).withName("llama_model_tensor_buft_override");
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
    
    /** Layout for llama_embd */
    public static final StructLayout EMBD_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("data"),
            ValueLayout.JAVA_LONG.withName("n_rows"),
            ValueLayout.JAVA_LONG.withName("n_embd")
    ).withName("llama_embd");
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
    public static final VarHandle MODEL_N_GPU_LAYERS = modelField("n_gpu_layers", ValueLayout.JAVA_INT);
    public static final VarHandle MODEL_LOAD_MODE = modelField("load_mode", ValueLayout.JAVA_INT);
    public static final VarHandle MODEL_LAZY_MODE = modelField("lazy_mode", ValueLayout.JAVA_INT);
    public static final VarHandle MODEL_PROGRESS_CALLBACK = modelField("progress_callback", ValueLayout.ADDRESS);
    public static final VarHandle MODEL_KV_OVERRIDES = modelField("kv_overrides", ValueLayout.ADDRESS);
    public static final VarHandle MODEL_CHECK_TENSORS = modelField("check_tensors", ValueLayout.JAVA_BYTE);
    public static final VarHandle MODEL_USE_EXTRA_BUFTS = modelField("use_extra_bufts", ValueLayout.JAVA_BYTE);
    public static final VarHandle MODEL_NO_HOST = modelField("no_host", ValueLayout.JAVA_BYTE);
    public static final VarHandle MODEL_TENSOR_BUFT_OVERRIDES = modelField("tensor_buft_overrides", ValueLayout.ADDRESS);
    public static final VarHandle TENSOR_BUFT_OVERRIDE_PATTERN = TENSOR_BUFT_OVERRIDE_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("pattern"));
    public static final VarHandle TENSOR_BUFT_OVERRIDE_BUFT = TENSOR_BUFT_OVERRIDE_LAYOUT.varHandle(MemoryLayout.PathElement.groupElement("buft"));
    
    // ============================================================================
    // CACHED VARHANDLES - Context Params
    // ============================================================================
    // Context
    public static final VarHandle CONTEXT_N_CTX = contextField("n_ctx", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_N_BATCH = contextField("n_batch", ValueLayout.JAVA_INT);
    
    // ============================================================================
    // CACHED VARHANDLES
    // ============================================================================
    public static final VarHandle CONTEXT_N_UBATCH = contextField("n_ubatch", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_N_THREADS = contextField("n_threads", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_N_THREADS_BATCH = contextField("n_threads_batch", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_OFFLOAD_KQV = contextField("offload_kqv", ValueLayout.JAVA_BYTE);
    public static final VarHandle CONTEXT_FLASH_ATTN_TYPE = contextField("flash_attn_type", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_NO_PERF = contextField("no_perf", ValueLayout.JAVA_BYTE);
    public static final VarHandle CONTEXT_EMBEDDINGS = contextField("embeddings", ValueLayout.JAVA_BYTE);
    public static final VarHandle CONTEXT_K_CACHE_TYPE = contextField("type_k", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_V_CACHE_TYPE = contextField("type_v", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_MOE_CACHE_SIZE = contextField("moe_cache_size", ValueLayout.JAVA_LONG);
    public static final VarHandle CONTEXT_MOE_CACHE_CPU_SHARE = contextField("moe_cache_cpu_share", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_N_SEQ_MAX = contextField("n_seq_max", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_ROPE_SCALING_TYPE = contextField("rope_scaling_type", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_ROPE_FREQ_BASE = contextField("rope_freq_base", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_ROPE_FREQ_SCALE = contextField("rope_freq_scale", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_YARN_EXT_FACTOR = contextField("yarn_ext_factor", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_YARN_ATTN_FACTOR = contextField("yarn_attn_factor", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_YARN_BETA_FAST = contextField("yarn_beta_fast", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_YARN_BETA_SLOW = contextField("yarn_beta_slow", ValueLayout.JAVA_FLOAT);
    public static final VarHandle CONTEXT_YARN_ORIG_CTX = contextField("yarn_orig_ctx", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_POOLING_TYPE = contextField("pooling_type", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_ATTENTION_TYPE = contextField("attention_type", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_TYPE_ACT = contextField("type_act", ValueLayout.JAVA_INT);
    public static final VarHandle CONTEXT_KV_OFFLOAD_DIR = contextField("kv_offload_dir", ValueLayout.ADDRESS);
    public static final VarHandle CONTEXT_SWA_FULL = contextField("swa_full", ValueLayout.JAVA_BYTE);
    public static final VarHandle CONTEXT_KV_UNIFIED = contextField("kv_unified", ValueLayout.JAVA_BYTE);
    public static final VarHandle CONTEXT_OP_OFFLOAD = contextField("op_offload", ValueLayout.JAVA_BYTE);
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
    public static final MethodHandle llama_vocab_get_text;
    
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
    public static final MethodHandle llama_model_n_cls_out;
    public static final MethodHandle llama_model_cls_label;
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
    public static final MethodHandle llama_memory_seq_pos_min;
    public static final MethodHandle llama_n_seq_max;
    public static final MethodHandle llama_state_load_file;
    public static final MethodHandle llama_state_save_file;
    public static final MethodHandle llama_state_seq_get_size_ext;
    public static final MethodHandle llama_state_seq_get_data_ext;
    public static final MethodHandle llama_state_seq_set_data_ext;
    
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
    public static final MethodHandle llama_model_meta_arr_n;
    public static final MethodHandle llama_model_meta_arr_str;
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
    
    static {
        try {
            structs.requireUnchanged(TENSOR_BUFT_OVERRIDE_LAYOUT, BATCH_LAYOUT, SAMPLER_CHAIN_PARAMS_LAYOUT, CHAT_LAYOUT,
                    LOGIT_BIAS_LAYOUT, PERF_CONTEXT_DATA_LAYOUT);
            if (has("llama_batch_ext_add_embd")) structs.requireUnchanged(EMBD_LAYOUT);
            
            // Core Lifecycle
            llama_backend_init = bind("llama_backend_init",
                    FunctionDescriptor.ofVoid()
            );
            
            llama_backend_free = bind("llama_backend_free",
                    FunctionDescriptor.ofVoid()
            );
            
            // Default parameters - return structs by value
            llama_model_default_params = bind("llama_model_default_params",
                    FunctionDescriptor.of(MODEL_PARAMS_LAYOUT)
            );
            
            llama_context_default_params = bind("llama_context_default_params",
                    FunctionDescriptor.of(CONTEXT_PARAMS_LAYOUT)
            );
            
            llama_sampler_chain_default_params = bind("llama_sampler_chain_default_params",
                    FunctionDescriptor.of(SAMPLER_CHAIN_PARAMS_LAYOUT)
            );
            
            llama_model_load_from_file = bind("llama_model_load_from_file",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, MODEL_PARAMS_LAYOUT)
            );
            
            llama_model_free = bind("llama_model_free",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_init_from_model = bind("llama_init_from_model",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, CONTEXT_PARAMS_LAYOUT)
            );
            
            llama_free = bind("llama_free",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            // Vocab
            llama_model_get_vocab = bind("llama_model_get_vocab",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_vocab_n_tokens = bind("llama_vocab_n_tokens",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_bos = bind("llama_vocab_bos",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_eos = bind("llama_vocab_eos",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_attr = bind("llama_vocab_get_attr",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_get_text = bind("llama_vocab_get_text",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_is_eog = bind("llama_vocab_is_eog",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_eot = bind("llama_vocab_eot",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_nl = bind("llama_vocab_nl",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            // Model introspection
            llama_model_n_ctx_train = bind("llama_model_n_ctx_train",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_embd = bind("llama_model_n_embd",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer = bind("llama_model_n_layer",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_desc = bind("llama_model_desc",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_size = bind("llama_model_size",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_model_n_params = bind("llama_model_n_params",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            // Tokenization
            llama_tokenize = bind("llama_tokenize",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_token_to_piece = bind("llama_token_to_piece",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_detokenize = bind("llama_detokenize",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_BOOLEAN)
            );
            
            // Batch processing
            llama_batch_get_one = bind("llama_batch_get_one",
                    FunctionDescriptor.of(BATCH_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_batch_init = bind("llama_batch_init",
                    FunctionDescriptor.of(BATCH_LAYOUT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_batch_free = bind("llama_batch_free",
                    FunctionDescriptor.ofVoid(BATCH_LAYOUT)
            );
            
            llama_decode = bind("llama_decode",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, BATCH_LAYOUT)
            );
            
            llama_get_logits = bind("llama_get_logits",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_get_logits_ith = bind("llama_get_logits_ith",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_get_embeddings = bind("llama_get_embeddings",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_get_embeddings_ith = bind("llama_get_embeddings_ith",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_get_embeddings_seq = bind("llama_get_embeddings_seq",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_pooling_type = bind("llama_pooling_type",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_cls_out = bind("llama_model_n_cls_out",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_cls_label = bind("llama_model_cls_label",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            // Sampling
            llama_sampler_chain_init = bind("llama_sampler_chain_init",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, SAMPLER_CHAIN_PARAMS_LAYOUT)
            );
            
            llama_sampler_chain_add = bind("llama_sampler_chain_add",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_greedy = bind("llama_sampler_init_greedy",
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_dist = bind("llama_sampler_init_dist",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_k = bind("llama_sampler_init_top_k",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_p = bind("llama_sampler_init_top_p",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_min_p = bind("llama_sampler_init_min_p",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_temp = bind("llama_sampler_init_temp",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_sample = bind("llama_sampler_sample",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_free = bind("llama_sampler_free",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            // KV cache management
            llama_get_memory = bind("llama_get_memory",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_memory_clear = bind("llama_memory_clear",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_memory_seq_rm = bind("llama_memory_seq_rm",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_cp = bind("llama_memory_seq_cp",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_keep = bind("llama_memory_seq_keep",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_add = bind("llama_memory_seq_add",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_seq_div = bind("llama_memory_seq_div",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_memory_can_shift = bind("llama_memory_can_shift",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_memory_seq_pos_max = bind("llama_memory_seq_pos_max",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            // State management
            llama_state_get_size = bind("llama_state_get_size",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_state_get_data = bind("llama_state_get_data",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_set_data = bind("llama_state_set_data",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_seq_get_size = bind("llama_state_seq_get_size",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_get_data = bind("llama_state_seq_get_data",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_set_data = bind("llama_state_seq_set_data",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_save_file = bind("llama_state_seq_save_file",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_seq_load_file = bind("llama_state_seq_load_file",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_memory_seq_pos_min = bind("llama_memory_seq_pos_min",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_n_seq_max = bind("llama_n_seq_max",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_state_load_file = bind("llama_state_load_file",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
            );
            
            llama_state_save_file = bind("llama_state_save_file",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_state_seq_get_size_ext = bind("llama_state_seq_get_size_ext",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_get_data_ext = bind("llama_state_seq_get_data_ext",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            llama_state_seq_set_data_ext = bind("llama_state_seq_set_data_ext",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)
            );
            
            // Performance telemetry
            llama_perf_context = bind("llama_perf_context",
                    FunctionDescriptor.of(PERF_CONTEXT_DATA_LAYOUT, ValueLayout.ADDRESS)
            );
            
            llama_perf_context_print = bind("llama_perf_context_print",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_context_reset = bind("llama_perf_context_reset",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_sampler_print = bind("llama_perf_sampler_print",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_perf_sampler_reset = bind("llama_perf_sampler_reset",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            ggml_type_name = lookup.find("ggml_type_name")
                    .map(address -> linker.downcallHandle(address,
                            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)))
                    .orElse(null);
            
            // Grammar Sampler
            llama_sampler_init_grammar = bind("llama_sampler_init_grammar",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            // Remaining samplers
            llama_sampler_init_typical = bind("llama_sampler_init_typical",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_temp_ext = bind("llama_sampler_init_temp_ext",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_xtc = bind("llama_sampler_init_xtc",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_top_n_sigma = bind("llama_sampler_init_top_n_sigma",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_mirostat = bind("llama_sampler_init_mirostat",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_mirostat_v2 = bind("llama_sampler_init_mirostat_v2",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_grammar_lazy_patterns = bind("llama_sampler_init_grammar_lazy_patterns",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_penalties = bind("llama_sampler_init_penalties",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT)
            );
            
            llama_sampler_init_dry = bind("llama_sampler_init_dry",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_sampler_init_adaptive_p = bind("llama_sampler_init_adaptive_p",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_init_logit_bias = bind("llama_sampler_init_logit_bias",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_sampler_init_infill = bind("llama_sampler_init_infill",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_sampler_accept = bind("llama_sampler_accept",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_sampler_reset = bind("llama_sampler_reset",
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_suppress_tokens = bind("llama_vocab_get_suppress_tokens",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            // Model, vocab and library information
            llama_model_n_embd_inp = bind("llama_model_n_embd_inp",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_embd_out = bind("llama_model_n_embd_out",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer_nextn = bind("llama_model_n_layer_nextn",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_layer_swa = bind("llama_model_n_layer_swa",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_head = bind("llama_model_n_head",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_head_kv = bind("llama_model_n_head_kv",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_n_swa = bind("llama_model_n_swa",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_ftype = bind("llama_model_ftype",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_meta_count = bind("llama_model_meta_count",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_decoder_start_token = bind("llama_model_decoder_start_token",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_model_has_encoder = bind("llama_model_has_encoder",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_has_decoder = bind("llama_model_has_decoder",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_recurrent = bind("llama_model_is_recurrent",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_hybrid = bind("llama_model_is_hybrid",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_is_diffusion = bind("llama_model_is_diffusion",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_model_rope_freq_scale_train = bind("llama_model_rope_freq_scale_train",
                    FunctionDescriptor.of(ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS)
            );
            
            llama_model_meta_val_str = bind("llama_model_meta_val_str",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_meta_arr_n = bind("llama_model_meta_arr_n",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_model_meta_arr_str = bind("llama_model_meta_arr_str",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_model_meta_key_by_index = bind("llama_model_meta_key_by_index",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_model_meta_val_str_by_index = bind("llama_model_meta_val_str_by_index",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG)
            );
            
            llama_ftype_name = bind("llama_ftype_name",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_sep = bind("llama_vocab_sep",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_pad = bind("llama_vocab_pad",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_mask = bind("llama_vocab_mask",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_pre = bind("llama_vocab_fim_pre",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_suf = bind("llama_vocab_fim_suf",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_mid = bind("llama_vocab_fim_mid",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_pad = bind("llama_vocab_fim_pad",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_rep = bind("llama_vocab_fim_rep",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_fim_sep = bind("llama_vocab_fim_sep",
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_bos = bind("llama_vocab_get_add_bos",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_eos = bind("llama_vocab_get_add_eos",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_add_sep = bind("llama_vocab_get_add_sep",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS)
            );
            
            llama_vocab_get_score = bind("llama_vocab_get_score",
                    FunctionDescriptor.of(ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_vocab_is_control = bind("llama_vocab_is_control",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT)
            );
            
            llama_version = bind("llama_version",
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_print_system_info = bind("llama_print_system_info",
                    FunctionDescriptor.of(ValueLayout.ADDRESS)
            );
            
            llama_max_devices = bind("llama_max_devices",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG)
            );
            
            llama_max_parallel_sequences = bind("llama_max_parallel_sequences",
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG)
            );
            
            llama_supports_mmap = bind("llama_supports_mmap",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_mlock = bind("llama_supports_mlock",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_gpu_offload = bind("llama_supports_gpu_offload",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            llama_supports_rpc = bind("llama_supports_rpc",
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN)
            );
            
            // Chat Templates
            llama_model_chat_template = bind("llama_model_chat_template",
                    FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS)
            );
            
            llama_chat_apply_template = bind("llama_chat_apply_template",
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
            throw NativeCalls.failure("Failed to initialize LlamaBindings", e);
        }
    }
    
    // ============================================================================
    // DIFFERENCES BETWEEN LLAMA.CPP BUILDS
    // ============================================================================
    
    /**
     * Bind a function of llama.cpp. If the loaded library lacks it, or its llama.h declares it differently,
     * calling the handle throws an {@link UnsupportedOperationException} that says so.
     */
    static MethodHandle bind(String function, FunctionDescriptor descriptor) {
        Optional<MemorySegment> address = lookup.find(function);
        String problem = address.isEmpty()
                ? "The loaded llama.cpp build has no " + function
                : difference(function, descriptor).map(d -> "LlamaFFM cannot call " + function + " of the loaded llama.cpp build: " + d).orElse(null);
        if (problem == null) return linker.downcallHandle(address.get(), descriptor);
        
        // Same type as the real handle, so callers need no special case
        MethodType type = linker.downcallHandle(descriptor).type().dropParameterTypes(0, 1);
        return MethodHandles.foldArguments(MethodHandles.empty(type),
                MethodHandles.insertArguments(UNSUPPORTED, 0, problem));
    }
    
    /** Get the handle without a check against llama.h, for a caller that handles the differences itself */
    static MethodHandle bindUnchecked(String function, FunctionDescriptor descriptor) {
        return linker.downcallHandle(lookup.find(function).orElseThrow(), descriptor);
    }
    
    /** Check that the fields that the library's llama.h has in these structs are where LlamaFFM expects them */
    static void requireSameFields(StructLayout... layouts) {
        if (structs.header() == null) return;
        for (StructLayout expected : layouts) {
            if (!StructLayouts.agree(structs.header().struct(expected.name().orElseThrow()), expected)) {
                throw new IllegalStateException("The loaded llama library has a different struct " + expected.name().orElseThrow()
                        + ". It needs a newer version of LlamaFFM.");
            }
        }
    }
    
    private static Optional<String> difference(String function, FunctionDescriptor descriptor) {
        return structs.header() == null ? Optional.empty() : structs.header().difference(function, descriptor);
    }
    
    /** The address of a function of llama.cpp, for passing it to another one */
    static MemorySegment address(String function) {
        return lookup.find(function).orElseThrow();
    }
    
    /**
     * Whether the loaded library has a function. Builds of llama.cpp differ in what they offer
     */
    public static boolean has(String function) {
        return lookup.find(function).isPresent();
    }
    
    /**
     * Whether a parameter struct of the loaded library has a field
     */
    public static boolean hasField(StructLayout struct, String name) {
        return struct.memberLayouts().stream().anyMatch(member -> member.name().equals(Optional.of(name)));
    }
    
    static VarHandle modelField(String name, ValueLayout type) {
        return field(MODEL_PARAMS_LAYOUT, name, type);
    }
    
    private static VarHandle contextField(String name, ValueLayout type) {
        return field(CONTEXT_PARAMS_LAYOUT, name, type);
    }
    
    /**
     * Get the handle for a field of a parameter struct. If the loaded library's struct lacks it, using the handle
     * throws an {@link UnsupportedOperationException}. So set a field that some supported builds lack only if
     * the user asked for something other than llama.cpp's default.
     */
    static VarHandle field(StructLayout struct, String name, ValueLayout type) {
        for (MemoryLayout member : struct.memberLayouts()) {
            if (!member.name().equals(Optional.of(name))) continue;
            if (!LlamaHeader.sameKind((ValueLayout) member, type)) break;
            return struct.varHandle(MemoryLayout.PathElement.groupElement(name));
        }
        String problem = "The loaded llama.cpp build does not support the setting " + name + " of " + struct.name().orElse("the struct");
        MethodHandle refuse = MethodHandles.foldArguments(MethodHandles.identity(MemorySegment.class),
                MethodHandles.insertArguments(UNSUPPORTED, 0, problem));
        return MethodHandles.filterCoordinates(type.varHandle(), 0, refuse);
    }
    
    private static MethodHandle unsupported() {
        try {
            return MethodHandles.lookup().findStatic(LlamaBindings.class, "throwUnsupported",
                    MethodType.methodType(void.class, String.class));
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }
    
    private static void throwUnsupported(String problem) {
        throw new UnsupportedOperationException(problem);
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
            throw NativeCalls.failure("Failed to initialize llama backend", t);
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
            throw NativeCalls.failure("Failed to free llama backend", t);
        }
    }
    
    /** The highest ggml type id that LlamaFFM uses (F8_E4M3) */
    private static final int LAST_KNOWN_TYPE = 43;
    
    /**
     * Get the loaded library's name for a ggml tensor type
     *
     * @return the name, "none" for an id the library does not define, or null if it does not expose type names
     */
    public static String typeName(int typeId) {
        if (ggml_type_name == null) return null;
        try {
            // ggml_type_name does not check the id. Builds before b12000 end at 42, and are the ones without a name
            // for LLAMA_FTYPE_MOSTLY_F8_E4M3 (42), which came together with type 43
            if (typeId < 0 || typeId > LAST_KNOWN_TYPE) return "none";
            if (typeId == LAST_KNOWN_TYPE) {
                String name = NativeMemoryUtils.readCString((MemorySegment) llama_ftype_name.invoke(42));
                if (!name.toLowerCase(Locale.ROOT).contains("f8")) return "none";
            }
            MemorySegment name = (MemorySegment) ggml_type_name.invoke(typeId);
            return name.address() == 0L ? "none" : NativeMemoryUtils.readCString(name);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get name of ggml type " + typeId, t);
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
            throw NativeCalls.failure("Failed to get the CPU buffer type", t);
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
    
    /** The logger that llama.cpp calls, for the other libraries of llama.cpp. Null if it could not be installed */
    static MemorySegment logStub() {
        return LOG_STUB;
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