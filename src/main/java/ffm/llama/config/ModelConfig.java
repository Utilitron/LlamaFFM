package ffm.llama.config;

import ffm.llama.enums.KVCacheType;

/**
 * Configuration for LLM Model
 */
public class ModelConfig {
    
    /**
     * Number of layers to offload to GPU (0 = CPU only).
     */
    private final int gpuLayers;
    
    /**
     * Whether to offload the entire KV cache to GPU.
     */
    private final boolean offloadKvToGpu;
    
    /**
     * Use memory mapping for model loading. Recommended for large models on SSD
     */
    private final boolean useMmap;
    
    /**
     * Lock model pages in RAM to prevent swapping to disk.
     */
    private final boolean useMlock;
    
    /**
     * Maximum context size in tokens.
     */
    private final int contextSize;
    
    /**
     * Batch size for prompt processing (prefill phase).
     */
    private final int batchSize;
    
    /**
     * Number of CPU threads used for inference on CPU‑resident layers.
     */
    private final int cpuThreads;
    
    /**
     * Defragmentation threshold for KV cache. Has no effect: llama.cpp removed this setting.
     */
    private final float defragThreshold;
    
    /**
     * Enable flash attention (reduces memory, increases compute)
     */
    private final boolean flashAttention;
    
    /**
     * Enable embeddings
     */
    private final boolean embeddings;
    
    /**
     * Key cache precision
     */
    private final KVCacheType cacheTypeK;
    
    /**
     * Value cache precision
     */
    private final KVCacheType cacheTypeV;
    
    /**
     * Optional JSON schema for constrained decoding (sets enableGrammar automatically).
     */
    private final String jsonSchema;
    
    /**
     * Enable GBNF grammar enforcement.
     */
    private final boolean enableGrammar;
    
    /**
     * Enable dynamic attention sharpening to mitigate quantization noise in extreme compression.
     * Formula: α(N) = 1 + c × √(ln N)
     */
    private final boolean dynamicAttentionSharpening;
    
    /**
     * Sharpening factor {@code c} in the dynamic attention formula {@code α(N) = 1 + c × √(ln N)}.
     * Valid range: [0.0, 1.0].
     */
    private final double attentionSharpeningFactor;  // c in α(N) = 1 + c × √(ln N)
    
    /**
     * Keep the experts of all Mixture of Experts (MoE) layers in RAM.
     */
    private final boolean cpuMoe;
    
    /**
     * Keep the experts of the first N layers in RAM.
     */
    private final int cpuMoeLayers;
    
    /**
     * Size in MiB of the GPU cache for experts kept in RAM (0 = disabled).
     */
    private final int moeCacheMiB;
    
    /**
     * Share of the MoE cache misses computed on the CPU instead of uploaded to the GPU.
     */
    private final float moeCacheCpuShare;
    
    private ModelConfig(Builder builder) {
        this.gpuLayers = builder.gpuLayers;
        this.offloadKvToGpu = builder.offloadKvToGpu;
        this.useMmap = builder.useMmap;
        this.useMlock = builder.useMlock;
        this.contextSize = builder.contextSize;
        this.batchSize = builder.batchSize;
        this.cpuThreads = builder.cpuThreads;
        this.defragThreshold = builder.defragThreshold;
        this.flashAttention = builder.flashAttention;
        this.embeddings = builder.embeddings;
        this.cacheTypeK = builder.cacheTypeK;
        this.cacheTypeV = builder.cacheTypeV;
        this.jsonSchema = builder.jsonSchema;
        this.enableGrammar = builder.enableGrammar;
        this.dynamicAttentionSharpening = builder.dynamicAttentionSharpening;
        this.attentionSharpeningFactor = builder.attentionSharpeningFactor;
        this.cpuMoe = builder.cpuMoe;
        this.cpuMoeLayers = builder.cpuMoeLayers;
        this.moeCacheMiB = builder.moeCacheMiB;
        this.moeCacheCpuShare = builder.moeCacheCpuShare;
    }
    
    /**
     * Create a sensible default configuration
     * Designed for consumer-grade hardware with balanced performance
     */
    public static ModelConfig createDefault() {
        return Builder.create()
                .gpuLayers(0)           // CPU-only by default (safest)
                .useMmap(true)          // Enable for large models on SSD
                .useMlock(false)        // Disable to avoid locking RAM
                .contextSize(2048)      // Reasonable default
                .batchSize(512)
                .cpuThreads(Runtime.getRuntime().availableProcessors())
                .flashAttention(false)
                .embeddings(false)
                .cacheTypeK(KVCacheType.F16)    // Standard precision
                .cacheTypeV(KVCacheType.F16)
                .build();
    }
    
    /**
     * Optimized for long-context RAG on consumer GPUs
     * Uses asymmetric TurboQuant: K=q8_0 (preserve positions), V=tq3_0 (aggressive)
     *
     * @return configuration suitable for 32K context RAG pipelines
     */
    public static ModelConfig longContextConsumer() {
        return Builder.create()
                .gpuLayers(99)
                .useMmap(true)
                .contextSize(32768)     // 32K context
                .batchSize(512)
                .flashAttention(true)
                .cacheTypeK(KVCacheType.Q8_0)       // Higher precision for keys
                .cacheTypeV(KVCacheType.TQ3_0)      // TurboQuant for values (5.2x compression)
                .dynamicAttentionSharpening(true)   // Mitigate quantization noise
                .attentionSharpeningFactor(0.1)
                .build();
    }
    
    /**
     * Extreme memory‑saving preset for 128K+ contexts.
     * Uses full TurboQuant pipeline with QJL error correction (~3.0 bits per value).
     *
     * @return highly compressed configuration for very long contexts
     */
    public static ModelConfig extremeCompression() {
        return Builder.create()
                .gpuLayers(99)
                .useMmap(true)
                .contextSize(131072)    // 128K context
                .batchSize(512)
                .flashAttention(true)
                .cacheTypeK(KVCacheType.TBQP3)      // TurboQuant + QJL (~3.0 bpw)
                .cacheTypeV(KVCacheType.TBQP3)
                .dynamicAttentionSharpening(true)
                .attentionSharpeningFactor(0.15)    // Higher for extreme compression
                .build();
    }
    
    /**
     * Calculate estimated KV cache size in GB for given context
     * Formula: n_ctx * n_layers * n_embd * 2 (K+V) * bytes_per_element
     * Assumes FP16 KV cache (2 bytes per element)
     *
     * @param nCtx    context size in tokens
     * @param nLayers number of transformer layers
     * @param nEmbd   embedding dimensionality
     * @return estimated memory in gigabytes
     */
    public static double estimateKvCacheSizeGB(int nCtx, int nLayers, int nEmbd) {
        long totalElements = (long) nCtx * nLayers * nEmbd * 2; // K + V
        long totalBytes = totalElements * 2; // FP16 = 2 bytes
        return totalBytes / 1_000_000_000.0;
    }
    
    public int getGpuLayers() {
        return gpuLayers;
    }
    
    public boolean isOffloadKvToGpu() {
        return offloadKvToGpu;
    }
    
    public boolean isUseMmap() {
        return useMmap;
    }
    
    public boolean isUseMlock() {
        return useMlock;
    }
    
    public int getContextSize() {
        return contextSize;
    }
    
    public int getBatchSize() {
        return batchSize;
    }
    
    public int getCpuThreads() {
        return cpuThreads;
    }
    
    /**
     * @deprecated llama.cpp removed this setting, so the value has no effect
     */
    @Deprecated
    public float getDefragThreshold() {
        return defragThreshold;
    }
    
    public boolean isFlashAttention() {
        return flashAttention;
    }
    
    public boolean isEmbeddings() {
        return embeddings;
    }
    
    public KVCacheType getCacheTypeK() {
        return cacheTypeK;
    }
    
    public KVCacheType getCacheTypeV() {
        return cacheTypeV;
    }
    
    public String getJsonSchema() {
        return jsonSchema;
    }
    
    public boolean isEnableGrammar() {
        return enableGrammar;
    }
    
    public boolean isDynamicAttentionSharpening() {
        return dynamicAttentionSharpening;
    }
    
    public double getAttentionSharpeningFactor() {
        return attentionSharpeningFactor;
    }
    
    public boolean isCpuMoe() {
        return cpuMoe;
    }
    
    public int getCpuMoeLayers() {
        return cpuMoeLayers;
    }
    
    public int getMoeCacheMiB() {
        return moeCacheMiB;
    }
    
    public float getMoeCacheCpuShare() {
        return moeCacheCpuShare;
    }
    
    @Override
    public String toString() {
        return String.format(
                "ModelConfig[gpu_layers=%d, kv_gpu=%b, ctx=%d, batch=%d, threads=%d, defrag=%.2f, flash=%b, cacheK=%s, cacheV=%s, grammar=%b, dynAttn=%b, cpuMoe=%b, cpuMoeLayers=%d, moeCacheMiB=%d, moeCacheCpuShare=%.2f]",
                gpuLayers, offloadKvToGpu, contextSize, batchSize, cpuThreads, defragThreshold, flashAttention, cacheTypeK.name(), cacheTypeV.name(), enableGrammar, dynamicAttentionSharpening,
                cpuMoe, cpuMoeLayers, moeCacheMiB, moeCacheCpuShare
        );
    }
    
    /**
     * Builder for {@link ModelConfig} with fluent setter methods.
     */
    public static class Builder {
        private int gpuLayers = 0;
        private boolean offloadKvToGpu = false;
        private boolean useMmap = true;
        private boolean useMlock = false;
        private int contextSize = 2048;
        private int batchSize = 512;
        private int cpuThreads = Runtime.getRuntime().availableProcessors();
        private float defragThreshold = 0.1f;
        private boolean flashAttention = false;
        private boolean embeddings = false;
        private KVCacheType cacheTypeK = KVCacheType.F16;
        private KVCacheType cacheTypeV = KVCacheType.F16;
        private String jsonSchema = null;
        private boolean enableGrammar = false;
        private boolean dynamicAttentionSharpening = false;
        private double attentionSharpeningFactor = 0.1;
        private boolean cpuMoe = false;
        private int cpuMoeLayers = 0;
        private int moeCacheMiB = 0;
        private float moeCacheCpuShare = 0f;
        
        private Builder() {}
        
        public static Builder create() {
            return new Builder();
        }
        
        public Builder gpuLayers(int gpuLayers) {
            this.gpuLayers = gpuLayers;
            return this;
        }
        
        public Builder offloadKvToGpu(boolean offloadKvToGpu) {
            this.offloadKvToGpu = offloadKvToGpu;
            return this;
        }
        
        public Builder useMmap(boolean useMmap) {
            this.useMmap = useMmap;
            return this;
        }
        
        public Builder useMlock(boolean useMlock) {
            this.useMlock = useMlock;
            return this;
        }
        
        public Builder contextSize(int contextSize) {
            this.contextSize = contextSize;
            return this;
        }
        
        public Builder batchSize(int batchSize) {
            this.batchSize = batchSize;
            return this;
        }
        
        public Builder cpuThreads(int cpuThreads) {
            this.cpuThreads = cpuThreads;
            return this;
        }
        
        /**
         * @deprecated llama.cpp removed this setting, so the value has no effect
         */
        @Deprecated
        public Builder defragThreshold(float defragThreshold) {
            this.defragThreshold = defragThreshold;
            return this;
        }
        
        public Builder flashAttention(boolean flashAttention) {
            this.flashAttention = flashAttention;
            return this;
        }
        
        public Builder embeddings(boolean embeddings) {
            this.embeddings = embeddings;
            return this;
        }
        
        public Builder cacheTypeK(KVCacheType cacheType) {
            this.cacheTypeK = cacheType;
            return this;
        }
        
        public Builder cacheTypeV(KVCacheType cacheType) {
            this.cacheTypeV = cacheType;
            return this;
        }
        
        public Builder cacheType(KVCacheType cacheType) {
            this.cacheTypeK = cacheType;
            this.cacheTypeV = cacheType;
            return this;
        }
        
        public Builder jsonSchema(String schema) {
            this.jsonSchema = schema;
            this.enableGrammar = (schema != null);
            return this;
        }
        
        public Builder enableGrammar(boolean enable) {
            this.enableGrammar = enable;
            return this;
        }
        
        public Builder dynamicAttentionSharpening(boolean enable) {
            this.dynamicAttentionSharpening = enable;
            return this;
        }
        
        public Builder attentionSharpeningFactor(double factor) {
            if (factor < 0 || factor > 1.0) {
                throw new IllegalArgumentException("Sharpening factor must be between 0 and 1.0");
            }
            this.attentionSharpeningFactor = factor;
            return this;
        }
        
        /**
         * Keep the experts of all Mixture of Experts (MoE) layers in RAM, while the rest of the
         * offloaded layers stays on the GPU. Has no effect on models without experts.
         * Same as {@code --cpu-moe} in llama.cpp.
         */
        public Builder cpuMoe(boolean cpuMoe) {
            this.cpuMoe = cpuMoe;
            return this;
        }
        
        /**
         * Keep the experts of the first {@code layers} layers in RAM. {@link #cpuMoe} covers all layers.
         * Same as {@code --n-cpu-moe} in llama.cpp.
         */
        public Builder cpuMoeLayers(int layers) {
            if (layers < 0) {
                throw new IllegalArgumentException("Number of CPU MoE layers must not be negative");
            }
            this.cpuMoeLayers = layers;
            return this;
        }
        
        /**
         * Keep the most used of the experts in RAM in a GPU cache of this size, 0 to disable it.
         * Needs {@link #gpuLayers} and either {@link #cpuMoe} or {@link #cpuMoeLayers}.
         * Every context allocates its own cache. llama.cpp marks this setting as experimental.
         * Same as {@code --moe-cache-mib} in llama.cpp.
         */
        public Builder moeCacheMiB(int mebibytes) {
            if (mebibytes < 0) {
                throw new IllegalArgumentException("MoE cache size must not be negative");
            }
            this.moeCacheMiB = mebibytes;
            return this;
        }
        
        /**
         * Share of the MoE cache misses that the CPU computes instead of uploading the experts to
         * the GPU, once the cache is full. llama.cpp marks this setting as experimental.
         * Same as {@code --moe-cache-cpu-share} in llama.cpp.
         *
         * @param share from 0 (upload all) to 1
         */
        public Builder moeCacheCpuShare(float share) {
            if (!(share >= 0f && share <= 1f)) {
                throw new IllegalArgumentException("MoE cache CPU share must be between 0 and 1");
            }
            this.moeCacheCpuShare = share;
            return this;
        }
        
        public ModelConfig build() {
            return new ModelConfig(this);
        }
    }
}
