package ffm.llama.config;

import ffm.llama.enums.AttentionType;
import ffm.llama.enums.KVCacheType;
import ffm.llama.enums.LazyMode;
import ffm.llama.enums.LoadMode;
import ffm.llama.enums.PoolingType;
import ffm.llama.enums.SplitMode;

import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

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
     * Optional JSON schema that generated text must match (sets enableGrammar automatically). GenerationSession and
     * LlmService apply it to samplers without a grammar of their own.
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
    
    // Described on the builder
    private final LoadMode loadMode;
    private final LazyMode lazyMode;
    private final boolean checkTensors;
    private final boolean repackWeights;
    private final boolean hostBuffers;
    private final Map<String, Object> metadataOverrides;
    private final LoadProgress loadProgress;
    private final int physicalBatchSize;
    private final int batchThreads;
    private final int maxSequences;
    private final RopeScaling ropeScaling;
    private final PoolingType poolingType;
    private final AttentionType attentionType;
    private final boolean autoFlashAttention;
    private final boolean bf16Activations;
    private final Path kvOffloadDirectory;
    private final boolean fullSlidingWindowCache;
    private final boolean unifiedKvCache;
    private final boolean offloadOperations;
    private final List<String> devices;
    private final SplitMode splitMode;
    private final int mainGpu;
    private final List<Float> tensorSplit;
    private final Map<String, String> tensorPlacement;
    private final ThreadPlacement threadPlacement;
    private final Map<Path, Float> loraAdapters;
    private final Map<Path, Float> controlVectors;
    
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
        this.loadMode = builder.loadMode;
        this.lazyMode = builder.lazyMode;
        this.checkTensors = builder.checkTensors;
        this.repackWeights = builder.repackWeights;
        this.hostBuffers = builder.hostBuffers;
        this.metadataOverrides = builder.metadataOverrides;
        this.loadProgress = builder.loadProgress;
        this.physicalBatchSize = builder.physicalBatchSize;
        this.batchThreads = builder.batchThreads;
        this.maxSequences = builder.maxSequences;
        this.ropeScaling = builder.ropeScaling;
        this.poolingType = builder.poolingType;
        this.attentionType = builder.attentionType;
        this.autoFlashAttention = builder.autoFlashAttention;
        this.bf16Activations = builder.bf16Activations;
        this.kvOffloadDirectory = builder.kvOffloadDirectory;
        this.fullSlidingWindowCache = builder.fullSlidingWindowCache;
        this.unifiedKvCache = builder.unifiedKvCache;
        this.offloadOperations = builder.offloadOperations;
        this.devices = builder.devices;
        this.splitMode = builder.splitMode;
        this.mainGpu = builder.mainGpu;
        this.tensorSplit = builder.tensorSplit;
        this.tensorPlacement = builder.tensorPlacement;
        this.threadPlacement = builder.threadPlacement;
        this.loraAdapters = builder.loraAdapters;
        this.controlVectors = builder.controlVectors;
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
     * Uses asymmetric quantization: K=q8_0 (preserve positions), V=q4_0 (aggressive)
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
                .cacheTypeV(KVCacheType.Q4_0)       // 4-bit values
                .dynamicAttentionSharpening(true)   // Mitigate quantization noise
                .attentionSharpeningFactor(0.1)
                .build();
    }
    
    /**
     * Extreme memory‑saving preset for 128K+ contexts.
     * Uses 4-bit keys and values, the smallest KV cache type available.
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
                .cacheTypeK(KVCacheType.Q4_0)
                .cacheTypeV(KVCacheType.Q4_0)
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
    
    public LoadMode getLoadMode() {
        return loadMode;
    }
    
    public LazyMode getLazyMode() {
        return lazyMode;
    }
    
    public boolean isCheckTensors() {
        return checkTensors;
    }
    
    public boolean isRepackWeights() {
        return repackWeights;
    }
    
    public boolean isHostBuffers() {
        return hostBuffers;
    }
    
    public Map<String, Object> getMetadataOverrides() {
        return metadataOverrides;
    }
    
    public LoadProgress getLoadProgress() {
        return loadProgress;
    }
    
    public int getPhysicalBatchSize() {
        return physicalBatchSize;
    }
    
    public int getBatchThreads() {
        return batchThreads;
    }
    
    public int getMaxSequences() {
        return maxSequences;
    }
    
    public RopeScaling getRopeScaling() {
        return ropeScaling;
    }
    
    public PoolingType getPoolingType() {
        return poolingType;
    }
    
    public AttentionType getAttentionType() {
        return attentionType;
    }
    
    public boolean isAutoFlashAttention() {
        return autoFlashAttention;
    }
    
    public boolean isBf16Activations() {
        return bf16Activations;
    }
    
    public Path getKvOffloadDirectory() {
        return kvOffloadDirectory;
    }
    
    public boolean isFullSlidingWindowCache() {
        return fullSlidingWindowCache;
    }
    
    public boolean isUnifiedKvCache() {
        return unifiedKvCache;
    }
    
    public boolean isOffloadOperations() {
        return offloadOperations;
    }
    
    public List<String> getDevices() {
        return devices;
    }
    
    public SplitMode getSplitMode() {
        return splitMode;
    }
    
    public int getMainGpu() {
        return mainGpu;
    }
    
    public List<Float> getTensorSplit() {
        return tensorSplit;
    }
    
    public Map<String, String> getTensorPlacement() {
        return tensorPlacement;
    }
    
    public ThreadPlacement getThreadPlacement() {
        return threadPlacement;
    }
    
    public Map<Path, Float> getLoraAdapters() {
        return loraAdapters;
    }
    
    public Map<Path, Float> getControlVectors() {
        return controlVectors;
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
        private LoadMode loadMode = null;
        private LazyMode lazyMode = LazyMode.AUTO;
        private boolean checkTensors = false;
        private boolean repackWeights = true;
        private boolean hostBuffers = true;
        private Map<String, Object> metadataOverrides = Map.of();
        private LoadProgress loadProgress = null;
        private int physicalBatchSize = 0;
        private int batchThreads = 0;
        private int maxSequences = 1;
        private RopeScaling ropeScaling = null;
        private PoolingType poolingType = PoolingType.UNSPECIFIED;
        private AttentionType attentionType = AttentionType.UNSPECIFIED;
        private boolean autoFlashAttention = false;
        private boolean bf16Activations = false;
        private Path kvOffloadDirectory = null;
        private boolean fullSlidingWindowCache = true;
        private boolean unifiedKvCache = false;
        private boolean offloadOperations = true;
        private List<String> devices = null;
        private SplitMode splitMode = null;
        private int mainGpu = 0;
        private List<Float> tensorSplit = List.of();
        private Map<String, String> tensorPlacement = Map.of();
        private ThreadPlacement threadPlacement = null;
        private Map<Path, Float> loraAdapters = Map.of();
        private Map<Path, Float> controlVectors = Map.of();
        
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
        
        /**
         * How to read the model file, in place of {@link #useMmap} and {@link #useMlock}. Null follows those
         * two.
         */
        public Builder loadMode(LoadMode loadMode) {
            this.loadMode = loadMode;
            return this;
        }
        
        /**
         * When to read large tensors that the model uses only in parts.
         */
        public Builder lazyMode(LazyMode lazyMode) {
            if (!(lazyMode != null)) throw new IllegalArgumentException("Invalid lazyMode: " + lazyMode);
            this.lazyMode = lazyMode;
            return this;
        }
        
        /**
         * Look for invalid values in the model file while loading.
         */
        public Builder checkTensors(boolean checkTensors) {
            this.checkTensors = checkTensors;
            return this;
        }
        
        /**
         * Convert weights on the CPU to a layout that computes faster. This turns off memory mapping for those
         * weights.
         * <p>
         * On Windows, llama.cpp builds before b13800 corrupt the heap when they free weights repacked for AMX, and
         * the program crashes when the model is closed. Turn this off there if the CPU has AMX.
         */
        public Builder repackWeights(boolean repackWeights) {
            this.repackWeights = repackWeights;
            return this;
        }
        
        /**
         * Load weights that stay in RAM into memory that the GPU can read directly.
         */
        public Builder hostBuffers(boolean hostBuffers) {
            this.hostBuffers = hostBuffers;
            return this;
        }
        
        /**
         * Replace settings of the model file, such as {@code tokenizer.ggml.add_bos_token}. The values are an
         * Integer, Long, Float, Double, Boolean or String, and must match the type in the file.
         */
        public Builder metadataOverrides(Map<String, Object> metadataOverrides) {
            metadataOverrides.forEach(Builder::requireOverride);
            this.metadataOverrides = Map.copyOf(metadataOverrides);
            return this;
        }
        
        /**
         * Called while the model loads.
         */
        public Builder loadProgress(LoadProgress loadProgress) {
            this.loadProgress = loadProgress;
            return this;
        }
        
        /**
         * Tokens computed at once. 0 uses the batch size, up to 512 when generating text.
         */
        public Builder physicalBatchSize(int physicalBatchSize) {
            if (!(physicalBatchSize >= 0)) throw new IllegalArgumentException("Invalid physicalBatchSize: " + physicalBatchSize);
            this.physicalBatchSize = physicalBatchSize;
            return this;
        }
        
        /**
         * Threads for reading prompts. 0 uses {@link #cpuThreads}.
         */
        public Builder batchThreads(int batchThreads) {
            if (!(batchThreads >= 0)) throw new IllegalArgumentException("Invalid batchThreads: " + batchThreads);
            this.batchThreads = batchThreads;
            return this;
        }
        
        /**
         * Number of separate texts one context can hold. They share the context size: unless the KV cache is
         * unified, each gets an equal part of it.
         */
        public Builder maxSequences(int maxSequences) {
            if (!(maxSequences > 0)) throw new IllegalArgumentException("Invalid maxSequences: " + maxSequences);
            this.maxSequences = maxSequences;
            return this;
        }
        
        /**
         * Stretch the position encoding for a longer context. Null follows the model file.
         */
        public Builder ropeScaling(RopeScaling ropeScaling) {
            this.ropeScaling = ropeScaling;
            return this;
        }
        
        /**
         * How to combine the embeddings of the tokens into one. Unspecified follows the model file.
         */
        public Builder poolingType(PoolingType poolingType) {
            if (!(poolingType != null)) throw new IllegalArgumentException("Invalid poolingType: " + poolingType);
            this.poolingType = poolingType;
            return this;
        }
        
        /**
         * Which tokens each token can see, for embeddings.
         */
        public Builder attentionType(AttentionType attentionType) {
            if (!(attentionType != null)) throw new IllegalArgumentException("Invalid attentionType: " + attentionType);
            this.attentionType = attentionType;
            return this;
        }
        
        /**
         * Let llama.cpp decide whether to use flash attention, unless {@link #flashAttention} is on.
         */
        public Builder autoFlashAttention(boolean autoFlashAttention) {
            this.autoFlashAttention = autoFlashAttention;
            return this;
        }
        
        /**
         * Compute with 16-bit numbers where the model and the device support it. llama.cpp marks this setting
         * as experimental.
         */
        public Builder bf16Activations(boolean bf16Activations) {
            this.bf16Activations = bf16Activations;
            return this;
        }
        
        /**
         * Directory for a file that holds the KV cache of sparse attention layers, for models that have them.
         * Linux and macOS only. llama.cpp marks this setting as experimental.
         */
        public Builder kvOffloadDirectory(Path kvOffloadDirectory) {
            this.kvOffloadDirectory = kvOffloadDirectory;
            return this;
        }
        
        /**
         * For models with a sliding attention window: keep the whole text in the KV cache instead of only the
         * window. Turning it off saves memory, but then old text cannot be brought back.
         */
        public Builder fullSlidingWindowCache(boolean fullSlidingWindowCache) {
            this.fullSlidingWindowCache = fullSlidingWindowCache;
            return this;
        }
        
        /**
         * Share one KV cache between all sequences, so that each can use the whole context.
         */
        public Builder unifiedKvCache(boolean unifiedKvCache) {
            this.unifiedKvCache = unifiedKvCache;
            return this;
        }
        
        /**
         * Let the GPU also compute operations on weights that stay in RAM.
         */
        public Builder offloadOperations(boolean offloadOperations) {
            this.offloadOperations = offloadOperations;
            return this;
        }
        
        /**
         * GPUs to use, by their name in {@code ComputeDevice.list()}. Without names, the model runs without a
         * GPU. If this is never called, llama.cpp uses all of them.
         */
        public Builder devices(String... names) {
            this.devices = List.of(names);
            return this;
        }
        
        /**
         * How to divide the model between several GPUs. Null uses llama.cpp's default, which places whole
         * layers on each.
         */
        public Builder splitMode(SplitMode splitMode) {
            this.splitMode = splitMode;
            return this;
        }
        
        /**
         * Position of the GPU to use with {@link SplitMode#NONE}, counted from 0 in {@link #devices}.
         */
        public Builder mainGpu(int mainGpu) {
            if (mainGpu < 0) throw new IllegalArgumentException("Invalid mainGpu: " + mainGpu);
            this.mainGpu = mainGpu;
            return this;
        }
        
        /**
         * Share of the model for each GPU, in the order of {@link #devices}. For example, 3 and 1 give the first
         * three quarters. Without shares, llama.cpp divides by free memory.
         */
        public Builder tensorSplit(float... shares) {
            List<Float> list = new ArrayList<>();
            float sum = 0;
            for (float share : shares) {
                if (!(share >= 0) || Float.isInfinite(share)) throw new IllegalArgumentException("Invalid share: " + share);
                sum += share;
                list.add(share);
            }
            if (shares.length > 0 && sum == 0) throw new IllegalArgumentException("At least one share must be above 0");
            this.tensorSplit = List.copyOf(list);
            return this;
        }
        
        /**
         * Place chosen tensors on a device. Each key is a regular expression that is searched for in the tensor
         * names, and each value the name of a device, such as {@code CPU}. The first match counts, so use a map
         * that keeps its order if several can match. Same as {@code --override-tensor} in llama.cpp.
         */
        public Builder tensorPlacement(Map<String, String> tensorPlacement) {
            tensorPlacement.forEach((pattern, device) -> {
                if (pattern.isEmpty() || pattern.indexOf('\0') >= 0 || device == null) {
                    throw new IllegalArgumentException("Invalid tensor placement: " + pattern + " on " + device);
                }
            });
            this.tensorPlacement = Collections.unmodifiableMap(new LinkedHashMap<>(tensorPlacement));
            return this;
        }
        
        /**
         * Choose the CPU cores and the priority for the threads of each context. Null leaves both to llama.cpp.
         */
        public Builder threadPlacement(ThreadPlacement threadPlacement) {
            this.threadPlacement = threadPlacement;
            return this;
        }
        
        /**
         * LoRA adapter files to load with the model, each with its strength. 1 is the strength it was trained
         * with. Every context starts with all of them.
         */
        public Builder loraAdapters(Map<Path, Float> loraAdapters) {
            loraAdapters.forEach(Builder::requireStrength);
            this.loraAdapters = Map.copyOf(loraAdapters);
            return this;
        }
        
        /**
         * Control vector files, each with its strength. A negative strength steers the other way. Every context
         * starts with the sum of all of them.
         */
        public Builder controlVectors(Map<Path, Float> controlVectors) {
            controlVectors.forEach(Builder::requireStrength);
            this.controlVectors = Map.copyOf(controlVectors);
            return this;
        }
        
        private static void requireStrength(Path file, Float strength) {
            if (!Float.isFinite(strength)) throw new IllegalArgumentException("Invalid strength for " + file + ": " + strength);
        }
        
        private static void requireOverride(String key, Object value) {
            // llama.cpp has room for 127 bytes of each
            if (key.isEmpty() || !fits(key)) throw new IllegalArgumentException("Invalid metadata key: " + key);
            boolean valid = value instanceof String text ? fits(text)
                    : value instanceof Integer || value instanceof Long || value instanceof Float || value instanceof Double || value instanceof Boolean;
            if (!valid) throw new IllegalArgumentException("Invalid metadata value for " + key + ": " + value);
        }
        
        private static boolean fits(String text) {
            return text.indexOf('\0') < 0 && text.getBytes(StandardCharsets.UTF_8).length < 128;
        }
        
        public ModelConfig build() {
            return new ModelConfig(this);
        }
    }
}
