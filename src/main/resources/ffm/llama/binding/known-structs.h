// The parameter structs of the llama.cpp builds that LlamaFFM knows, copied from include/llama.h.
//
// LlamaFFM reads this file when it loads the library, and uses the structs that match it. When
// llama.cpp changes one of these structs, copy the new version to the end of its list, with a
// "since" line that names the first build with the change. Keep the older ones: they are what
// lets people use those builds.
//
// b10398 is the oldest build supported, because it is the first with llama_version(). Older ones
// also have other arguments for some samplers, which cannot be told from the library.

// since b10398
struct llama_model_params {
    ggml_backend_dev_t * devices;
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;
    int32_t n_gpu_layers;
    enum llama_split_mode split_mode;
    enum llama_load_mode load_mode;
    int32_t main_gpu;
    const float * tensor_split;
    llama_progress_callback progress_callback;
    void * progress_callback_user_data;
    const struct llama_model_kv_override * kv_overrides;
    bool vocab_only;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
    bool load_mtp;
};

// since b10653 (lazy_mode was called tensor_read_lazy before b10679, with the same values)
struct llama_model_params {
    ggml_backend_dev_t * devices;
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;
    int32_t n_gpu_layers;
    enum llama_split_mode split_mode;
    enum llama_load_mode load_mode;
    enum llama_lazy_mode lazy_mode;
    int32_t main_gpu;
    const float * tensor_split;
    llama_progress_callback progress_callback;
    void * progress_callback_user_data;
    const struct llama_model_kv_override * kv_overrides;
    bool vocab_only;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
    bool load_mtp;
};

// since b10679
struct llama_model_params {
    // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
    ggml_backend_dev_t * devices;

    // NULL-terminated list of buffer types to use for tensors that match a pattern
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;

    int32_t n_gpu_layers; // number of layers to store in VRAM, a negative value means all layers
    enum llama_split_mode split_mode; // how to split the model across multiple GPUs
    enum llama_load_mode  load_mode;  // how to load the model

    enum llama_lazy_mode lazy_mode; // on-demand reading of tensors marked by the arch

    // the GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE
    int32_t main_gpu;

    // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
    const float * tensor_split;

    // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
    // If the provided progress_callback returns true, model loading continues.
    // If it returns false, model loading is immediately aborted.
    llama_progress_callback progress_callback;

    // context pointer passed to the progress callback
    void * progress_callback_user_data;

    // override key-value pairs of the model meta data
    const struct llama_model_kv_override * kv_overrides;

    // Keep the booleans together to avoid misalignment during copy-by-value.
    bool vocab_only;      // only load the vocabulary, no weights
    bool check_tensors;   // validate model tensor data
    bool use_extra_bufts; // use extra buffer types (used for weight repacking)
    bool no_host;         // bypass host buffer allowing extra buffers to be used
    bool no_alloc;        // only load metadata and simulate memory allocations
    bool load_mtp;        // whether to load MTP layers
};

// since b10398
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b11480
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    size_t moe_cache_size;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b12191
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    size_t moe_cache_size;
    float moe_cache_cpu_share;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b12347
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    size_t moe_cache_size;
    float moe_cache_cpu_share;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b13576
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    size_t moe_cache_size;
    float moe_cache_cpu_share;
    const char * kv_offload_dir;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b13733
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    enum ggml_type type_act;
    size_t moe_cache_size;
    float moe_cache_cpu_share;
    const char * kv_offload_dir;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};

// since b13758
struct llama_context_params {
    uint32_t n_ctx;                 // text context, 0 = from model
    uint32_t n_batch;               // logical maximum batch size that can be submitted to llama_decode
    uint32_t n_ubatch;              // physical maximum batch size
    uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
    uint32_t n_rs_seq;              // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
    uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
    uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
    int32_t  n_threads;             // number of threads to use for generation
    int32_t  n_threads_batch;       // number of threads to use for batch processing

    enum llama_context_type      ctx_type;          // set the context type (e.g. MTP)
    enum llama_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum llama_rope_scaling_type`
    enum llama_pooling_type      pooling_type;      // whether to pool (sum) embedding results by sequence id
    enum llama_attention_type    attention_type;    // attention type to use for embeddings
    enum llama_flash_attn_type   flash_attn_type;   // when to enable Flash Attention

    // ref: https://github.com/ggml-org/llama.cpp/pull/2054
    float    rope_freq_base;   // RoPE base frequency, 0 = from model
    float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
    float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
    float    yarn_attn_factor; // YaRN magnitude scaling factor
    float    yarn_beta_fast;   // YaRN low correction dim
    float    yarn_beta_slow;   // YaRN high correction dim
    uint32_t yarn_orig_ctx;    // YaRN original context size

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    enum ggml_type type_k;   // data type for K cache [EXPERIMENTAL]
    enum ggml_type type_v;   // data type for V cache [EXPERIMENTAL]
    enum ggml_type type_act; // data type for activations: GGML_TYPE_F32, or GGML_TYPE_BF16 where the model and the devices support it (else F32) [EXPERIMENTAL]

    size_t moe_cache_size;      // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = disabled [EXPERIMENTAL]
    float  moe_cache_cpu_share; // share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]
    size_t moe_cache_host_size; // host RAM tier in bytes between the device cache and the model files, 0 = disabled [EXPERIMENTAL]

    // directory for a file that holds the K/V of the sparse attention layers, mapped to host memory, nullptr = off
    // Linux and macOS only [EXPERIMENTAL]
    const char * kv_offload_dir;

    // Abort callback
    // if it returns true, execution of llama_decode() will be aborted
    // currently works only with CPU execution
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // Keep the booleans together and at the end of the struct to avoid misalignment during copy-by-value.
    bool embeddings;  // if true, extract embeddings (together with logits, except for a pooling type other than NONE)
    bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
    bool no_perf;     // measure performance timings
    bool op_offload;  // offload host tensor operations to device
    bool swa_full;    // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
                      // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                      //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
    bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                      // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                      // ref: https://github.com/ggml-org/llama.cpp/pull/14363

    // [EXPERIMENTAL]
    // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
    // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
    struct llama_sampler_seq_config * samplers;
    size_t                            n_samplers;

    // a source/target/parent context
    // can be utilized in various ways, for example by sharing results or llama_memory between 2 contexts
    struct llama_context * ctx_other;
};
