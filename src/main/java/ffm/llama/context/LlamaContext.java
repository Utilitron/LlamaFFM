package ffm.llama.context;

import ffm.llama.batch.BatchDecoder;
import ffm.llama.binding.AdapterBindings;
import ffm.llama.binding.BackendBindings;
import ffm.llama.binding.BatchBindings;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.cache.KvCacheManager;
import ffm.llama.config.ModelConfig;
import ffm.llama.config.RopeScaling;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.context.state.ContextStateIO;
import ffm.llama.enums.FlashAttentionType;
import ffm.llama.enums.KVCacheType;
import ffm.llama.model.ControlVector;
import ffm.llama.model.LlamaModel;
import ffm.llama.model.LoraAdapter;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.PerformanceMonitor;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BooleanSupplier;

/**
 * Represents a llama.cpp inference context with model configuration.
 * Manages KV cache, batch processing, and performance monitoring.
 */
public class LlamaContext implements AutoCloseable {
    
    /**
     * Maximum physical batch size (ubatch) for processing.
     * This is a hardware/performance limit enforced by llama.cpp to prevent
     * memory issues and ensure efficient batching. The physical batch size
     * is capped at 512 regardless of the logical batch size configuration,
     * except for embeddings.
     */
    private static final int MAX_PHYSICAL_BATCH_SIZE = 512;
    
    private final MemorySegment ctx;
    private final LlamaModel model;
    private final ModelConfig modelConfig;
    private final Arena contextArena;
    private final KvCacheManager kvCache;
    private final BatchDecoder decoder;
    private final ContextStateIO contextStateIO;
    private final PerformanceMonitor performanceMonitor;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private MemorySegment threadPool;
    private MemorySegment abortStub;
    /** Samplers that run on the GPU, by sequence */
    private final Map<Integer, LlamaSampler> samplers = new HashMap<>();
    private volatile BooleanSupplier abortCheck;

    /**
     * Create a new context with default model configuration
     */
    public LlamaContext(LlamaModel model) {
        this(model, null);
    }
    
    /**
     * Create a new context with explicit model configuration
     *
     * @param model       The loaded model
     * @param modelConfig Model configuration (null = use model's config)
     */
    public LlamaContext(LlamaModel model, ModelConfig modelConfig) {
        this.model = model;
        
        // Determine model config to use
        if (modelConfig != null) {
            this.modelConfig = modelConfig;
        } else if (model.getModelConfig() != null) {
            this.modelConfig = model.getModelConfig();
        } else {
            throw new IllegalStateException("Model configuration could not be determined");
        }
        
        requireSupported(this.modelConfig.getCacheTypeK());
        requireSupported(this.modelConfig.getCacheTypeV());
        requireExpertsInRam(this.modelConfig, model.getModelConfig());
        
        // Shared, so that the context can be closed from another thread, such as a shutdown hook
        this.contextArena = Arena.ofShared();
        
        try {
            // Create context parameters struct
            MemorySegment contextParams = contextArena.allocate(LlamaBindings.CONTEXT_PARAMS_LAYOUT);
            
            // Get default parameters
            MemorySegment defaultParams = (MemorySegment) LlamaBindings.llama_context_default_params.invoke(contextArena);
            
            // Copy defaults to our arena
            MemorySegment.copy(defaultParams, 0, contextParams, 0, LlamaBindings.CONTEXT_PARAMS_LAYOUT.byteSize());
            
            // Apply model configuration
            applyModelConfigToContextParams(contextParams);
            
            // Create context
            this.ctx = (MemorySegment) LlamaBindings.llama_init_from_model.invoke(model.ptr(), contextParams);
            
            if (ctx.equals(MemorySegment.NULL)) {
                throw new RuntimeException("llama.cpp rejected the context settings or ran out of memory. "
                        + "LlamaBindings.enableLogging() shows the reason");
            }
            
            this.kvCache = new KvCacheManager(ctx, model);
            this.decoder = new BatchDecoder(ctx);
            this.contextStateIO = new ContextStateIO(ctx);
            this.performanceMonitor = new PerformanceMonitor(ctx);
            
            try {
                setLoraAdapters(model.getConfiguredLoraAdapters());
                ControlVector vector = null;
                for (Map.Entry<Path, Float> file : this.modelConfig.getControlVectors().entrySet()) {
                    ControlVector part = ControlVector.load(file.getKey()).times(file.getValue());
                    vector = vector == null ? part : vector.plus(part);
                }
                if (vector != null) setControlVector(vector);
                
                if (this.modelConfig.getThreadPlacement() != null) {
                    int threads = Math.max(this.modelConfig.getCpuThreads(), this.modelConfig.getBatchThreads());
                    this.threadPool = BackendBindings.newThreadPool(this.modelConfig.getThreadPlacement(), threads);
                    BackendBindings.llama_attach_threadpool.invoke(ctx, threadPool, threadPool);
                }
            } catch (Throwable t) {
                LlamaBindings.llama_free.invoke(ctx);
                if (threadPool != null) BackendBindings.freeThreadPool(threadPool);
                throw t;
            }
            
        } catch (Throwable t) {
            try { contextArena.close(); } catch (Exception ignored) {}
            if (t instanceof UnsupportedOperationException unsupported) throw unsupported;
            throw new RuntimeException("Failed to create context", t);
        }
    }
    
    /**
     * Apply model configuration to context parameters struct
     */
    private void applyModelConfigToContextParams(MemorySegment contextParams) {
        try {
            // Context size
            LlamaBindings.CONTEXT_N_CTX.set(contextParams, 0L, modelConfig.getContextSize());
            
            // Batch size
            LlamaBindings.CONTEXT_N_BATCH.set(contextParams, 0L, modelConfig.getBatchSize());
            
            // Physical batch size. Embedding models read the whole input in one physical batch
            int physicalBatchSize = modelConfig.getPhysicalBatchSize() > 0
                    ? modelConfig.getPhysicalBatchSize()
                    : modelConfig.isEmbeddings()
                    ? modelConfig.getBatchSize()
                    : Math.min(MAX_PHYSICAL_BATCH_SIZE, modelConfig.getBatchSize());
            LlamaBindings.CONTEXT_N_UBATCH.set(contextParams, 0L, physicalBatchSize);
            
            // CPU threads
            LlamaBindings.CONTEXT_N_THREADS.set(contextParams, 0L, modelConfig.getCpuThreads());
            
            // Batch threads
            LlamaBindings.CONTEXT_N_THREADS_BATCH.set(contextParams, 0L,
                    modelConfig.getBatchThreads() > 0 ? modelConfig.getBatchThreads() : modelConfig.getCpuThreads());
            
            // KV cache offloading
            LlamaBindings.CONTEXT_OFFLOAD_KQV.set(contextParams, 0L, (byte) (modelConfig.isOffloadKvToGpu() ? 1 : 0));
            
            // Flash attention (INT, correct field name)
            FlashAttentionType flashAttention = modelConfig.isFlashAttention() ? FlashAttentionType.ENABLED
                    : modelConfig.isAutoFlashAttention() ? FlashAttentionType.AUTO : FlashAttentionType.DISABLED;
            LlamaBindings.CONTEXT_FLASH_ATTN_TYPE.set(contextParams, 0L, flashAttention.getValue());
            
            // Performance metrics
            LlamaBindings.CONTEXT_NO_PERF.set(contextParams, 0L, (byte) 0);
            
            // Embeddings
            LlamaBindings.CONTEXT_EMBEDDINGS.set(contextParams, 0L, (byte) (modelConfig.isEmbeddings() ? 1 : 0));
            
            // KVCache Types
            LlamaBindings.CONTEXT_K_CACHE_TYPE.set(contextParams, 0L, (byte) (modelConfig.getCacheTypeK().getNativeId()));
            LlamaBindings.CONTEXT_V_CACHE_TYPE.set(contextParams, 0L, (byte) (modelConfig.getCacheTypeV().getNativeId()));
            
            // MoE cache, which older builds of llama.cpp lack
            if (modelConfig.getMoeCacheMiB() > 0) {
                LlamaBindings.CONTEXT_MOE_CACHE_SIZE.set(contextParams, 0L, modelConfig.getMoeCacheMiB() * 1024L * 1024L);
            }
            if (modelConfig.getMoeCacheCpuShare() > 0) {
                LlamaBindings.CONTEXT_MOE_CACHE_CPU_SHARE.set(contextParams, 0L, modelConfig.getMoeCacheCpuShare());
            }
            
            // Sequences and KV cache layout
            LlamaBindings.CONTEXT_N_SEQ_MAX.set(contextParams, 0L, modelConfig.getMaxSequences());
            LlamaBindings.CONTEXT_SWA_FULL.set(contextParams, 0L, (byte) (modelConfig.isFullSlidingWindowCache() ? 1 : 0));
            LlamaBindings.CONTEXT_KV_UNIFIED.set(contextParams, 0L, (byte) (modelConfig.isUnifiedKvCache() ? 1 : 0));
            if (modelConfig.getKvOffloadDirectory() != null) {
                LlamaBindings.CONTEXT_KV_OFFLOAD_DIR.set(contextParams, 0L,
                        contextArena.allocateFrom(modelConfig.getKvOffloadDirectory().toString()));
            }
            
            // Computation
            LlamaBindings.CONTEXT_POOLING_TYPE.set(contextParams, 0L, modelConfig.getPoolingType().getValue());
            LlamaBindings.CONTEXT_ATTENTION_TYPE.set(contextParams, 0L, modelConfig.getAttentionType().getValue());
            LlamaBindings.CONTEXT_OP_OFFLOAD.set(contextParams, 0L, (byte) (modelConfig.isOffloadOperations() ? 1 : 0));
            if (modelConfig.isBf16Activations()) {
                LlamaBindings.CONTEXT_TYPE_ACT.set(contextParams, 0L, KVCacheType.BF16.getNativeId());
            }
            
            RopeScaling rope = modelConfig.getRopeScaling();
            if (rope != null) {
                LlamaBindings.CONTEXT_ROPE_SCALING_TYPE.set(contextParams, 0L, rope.type().getValue());
                LlamaBindings.CONTEXT_ROPE_FREQ_BASE.set(contextParams, 0L, rope.frequencyBase());
                LlamaBindings.CONTEXT_ROPE_FREQ_SCALE.set(contextParams, 0L, rope.frequencyScale());
                LlamaBindings.CONTEXT_YARN_EXT_FACTOR.set(contextParams, 0L, rope.extFactor());
                LlamaBindings.CONTEXT_YARN_ATTN_FACTOR.set(contextParams, 0L, rope.attnFactor());
                LlamaBindings.CONTEXT_YARN_BETA_FAST.set(contextParams, 0L, rope.betaFast());
                LlamaBindings.CONTEXT_YARN_BETA_SLOW.set(contextParams, 0L, rope.betaSlow());
                LlamaBindings.CONTEXT_YARN_ORIG_CTX.set(contextParams, 0L, rope.originalContext());
            }
            
        } catch (UnsupportedOperationException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to apply model config to context params", t);
        }
    }
    
    /**
     * Reject cache types whose id means something else in the loaded library, or nothing at all.
     */
    private static void requireSupported(KVCacheType type) {
        String nativeName = LlamaBindings.typeName(type.getNativeId());
        if (nativeName != null && !nativeName.equals(type.getLlamaCppName())) {
            throw new IllegalArgumentException("KV cache type " + type + " is not supported by the loaded llama library: ggml type "
                    + type.getNativeId() + " is '" + nativeName + "', expected '" + type.getLlamaCppName() + "'");
        }
    }
    
    /**
     * Reject a MoE cache that has nothing to cache. llama.cpp only logs a warning and runs without it.
     */
    private static void requireExpertsInRam(ModelConfig config, ModelConfig loadedWith) {
        if (config.getMoeCacheMiB() == 0) return;
        if (loadedWith.getGpuLayers() == 0 || !(loadedWith.isCpuMoe() || loadedWith.getCpuMoeLayers() > 0 || !loadedWith.getTensorPlacement().isEmpty())) {
            throw new IllegalArgumentException("moeCacheMiB needs a model loaded with gpuLayers and with cpuMoe, cpuMoeLayers or tensorPlacement: "
                    + "the cache holds experts of GPU layers that are kept in RAM");
        }
    }
    
    /**
     * Use these LoRA adapters, each with its strength, in place of the current ones. An empty map switches all off.
     * Text already in the KV cache keeps the influence of the old adapters, so clear the cache if that matters.
     */
    public void setLoraAdapters(Map<LoraAdapter, Float> adapters) {
        ensureNotClosed();
        for (Map.Entry<LoraAdapter, Float> adapter : adapters.entrySet()) {
            if (adapter.getKey().getModel() != model) throw new IllegalArgumentException(adapter.getKey() + " belongs to another model");
            if (!Float.isFinite(adapter.getValue())) throw new IllegalArgumentException("Invalid strength: " + adapter.getValue());
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pointers = arena.allocate(ValueLayout.ADDRESS, Math.max(1, adapters.size()));
            MemorySegment scales = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1, adapters.size()));
            int i = 0;
            for (Map.Entry<LoraAdapter, Float> adapter : adapters.entrySet()) {
                pointers.setAtIndex(ValueLayout.ADDRESS, i, adapter.getKey().ptr());
                scales.setAtIndex(ValueLayout.JAVA_FLOAT, i++, adapter.getValue());
            }
            if ((int) AdapterBindings.llama_set_adapters_lora.invoke(ctx, pointers, (long) adapters.size(), scales) != 0) {
                throw new RuntimeException("llama.cpp rejected the LoRA adapters");
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to set LoRA adapters", t);
        }
    }
    
    /**
     * Steer all layers with this control vector in place of the current one. Null switches it off.
     * Text already in the KV cache keeps the influence of the old one, so clear the cache if that matters.
     */
    public void setControlVector(ControlVector vector) {
        setControlVector(vector, 1, model.getLayerCount());
    }
    
    /**
     * Steer the layers from {@code firstLayer} to {@code lastLayer}, both included and counted from 1.
     */
    public void setControlVector(ControlVector vector, int firstLayer, int lastLayer) {
        ensureNotClosed();
        int layers = model.getLayerCount();
        if (vector != null) {
            if (vector.getEmbeddingSize() != model.getEmbeddingSize() || vector.getLastLayer() > layers) {
                throw new IllegalArgumentException("The control vector was made for another model");
            }
            if (firstLayer < 1 || lastLayer < firstLayer || lastLayer > layers) {
                throw new IllegalArgumentException("Invalid layers: " + firstLayer + " to " + lastLayer);
            }
        }
        try (Arena arena = Arena.ofConfined()) {
            // Always all layers, since llama.cpp keeps the old values of layers that are left out
            MemorySegment data = vector == null ? MemorySegment.NULL : arena.allocateFrom(ValueLayout.JAVA_FLOAT, vector.toArray(layers));
            if ((int) AdapterBindings.llama_set_adapter_cvec.invoke(ctx, data, data.byteSize() / 4, model.getEmbeddingSize(), firstLayer, lastLayer) != 0) {
                throw new RuntimeException("llama.cpp rejected the control vector");
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to set the control vector", t);
        }
    }
    
    /**
     * Get the native pointer to the context
     */
    public MemorySegment ptr() { ensureNotClosed(); return ctx; }
    
    /**
     * Get the associated model
     */
    public LlamaModel getModel() {
        return model;
    }
    
    /**
     * Get model configuration
     */
    public ModelConfig getModelConfig() {
        return modelConfig;
    }
    
    /**
     * Get KV cache manager
     */
    public KvCacheManager kvCache() { ensureNotClosed(); return kvCache; }
    
    /**
     * Get batch decoder
     */
   
    public BatchDecoder decoder() { ensureNotClosed(); return decoder; }
    
    /**
     * Get context state IO
     */
    public ContextStateIO contextStateIO() { ensureNotClosed(); return contextStateIO; }
    
    /**
     * Get performance monitor
     */
    public PerformanceMonitor performanceMonitor() { ensureNotClosed(); return performanceMonitor; }
    
    /**
     * Set a check that can stop a running decode, for example while it reads a long prompt. It is called many times
     * from a native thread, so it must be fast. Stopping makes {@link BatchDecoder#decode} return 2, and the tokens
     * processed so far stay in the cache. Only the CPU and Metal parts of a model run the check.
     *
     * @param check Returns true to stop, or null to remove the check. An exception in it also stops
     */
    public void setAbortCheck(BooleanSupplier check) {
        ensureNotClosed();
        try {
            // The stub lives as long as the context, so only the first call makes one
            if (abortStub == null) {
                if (check == null) return;
                abortStub = Linker.nativeLinker().upcallStub(MethodHandles.lookup().bind(this, "shouldAbort",
                        MethodType.methodType(boolean.class, MemorySegment.class)),
                        FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS), contextArena);
            }
            abortCheck = check;
            BatchBindings.llama_set_abort_callback.invoke(ctx, check == null ? MemorySegment.NULL : abortStub, MemorySegment.NULL);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to set the abort check", t);
        }
    }
    
    /** An exception must not reach native code, where it ends the program */
    private boolean shouldAbort(MemorySegment data) {
        try {
            BooleanSupplier check = abortCheck;
            return check != null && check.getAsBoolean();
        } catch (Throwable t) {
            return true;
        }
    }
    
    /**
     * Run a sampler on the GPU as part of each decode, so that the scores of the whole vocabulary need not be copied
     * to the CPU. Set it before decoding the prompt. {@link LlamaSampler#sample} then returns the token, and
     * {@code getLogits} has no scores for the sequence. Each batch can ask for one result per sequence.
     * {@link ffm.llama.session.GenerationSession} does this for {@code SamplerConfig.gpuSampling}.
     * llama.cpp marks this as experimental.
     *
     * @param seqId   Sequence that the sampler is for
     * @param sampler The sampler, which can be set only once, or null to sample on the CPU again
     * @return false if llama.cpp cannot do this for the model, and samples on the CPU instead
     */
    public boolean setSampler(int seqId, LlamaSampler sampler) {
        ensureNotClosed();
        if (seqId < 0 || seqId >= modelConfig.getMaxSequences()) throw new IllegalArgumentException("Invalid sequence " + seqId);
        try {
            MemorySegment chain = sampler == null ? MemorySegment.NULL : sampler.attachTo(this);
            boolean accepted = (boolean) BatchBindings.llama_set_sampler.invoke(ctx, seqId, chain);
            if (accepted && sampler != null) samplers.put(seqId, sampler);
            else samplers.remove(seqId);
            return accepted;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to set the sampler", t);
        }
    }
    
    /**
     * Stop using a sampler. Called by the sampler before it closes, because llama.cpp keeps a pointer to it.
     */
    public void removeSampler(LlamaSampler sampler) {
        if (isClosed()) return;
        for (int seqId : List.copyOf(samplers.keySet())) {
            if (samplers.get(seqId) == sampler) setSampler(seqId, null);
        }
    }
    
    /**
     * Change the number of CPU threads
     *
     * @param threads      Threads for generating token by token
     * @param batchThreads Threads for reading prompts
     */
    public void setThreads(int threads, int batchThreads) {
        if (threads < 1 || batchThreads < 1) throw new IllegalArgumentException("At least 1 thread is needed");
        call(BatchBindings.llama_set_n_threads, threads, batchThreads);
    }
    
    /**
     * Switch between producing embeddings and text, see {@code ModelConfig.embeddings}. Some models support only one.
     */
    public void setEmbeddings(boolean embeddings) {
        call(BatchBindings.llama_set_embeddings, embeddings);
    }
    
    /**
     * Choose whether a token sees only the ones before it, as for generating text, or also the ones after it.
     */
    public void setCausalAttention(boolean causal) {
        call(BatchBindings.llama_set_causal_attn, causal);
    }
    
    /**
     * Wait for the GPU to finish. Reading results does this by itself, so it is only useful for measuring time.
     */
    public void synchronize() {
        call(BatchBindings.llama_synchronize);
    }
    
    private void call(MethodHandle function, Object... arguments) {
        ensureNotClosed();
        try {
            MethodHandles.insertArguments(function, 0, ctx).invokeWithArguments(arguments);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to change the context", t);
        }
    }
    
    // ============================================================================
    // UTILITIES
    // ============================================================================
    
    /**
     * Print context information to console
     */
    public void printInfo() {
        ensureNotClosed();
        System.out.println("=".repeat(60));
        System.out.println("Context Information");
        System.out.println("=".repeat(60));
        System.out.println("Context Size:     " + modelConfig.getContextSize());
        System.out.println("Batch Size:       " + modelConfig.getBatchSize());
        System.out.println("CPU Threads:      " + modelConfig.getCpuThreads());
        System.out.println("GPU Layers:       " + modelConfig.getGpuLayers());
        System.out.println("KV on GPU:        " + modelConfig.isOffloadKvToGpu());
        System.out.println("Flash Attn:       " + modelConfig.isFlashAttention());
        System.out.println("MoE Cache:        " + modelConfig.getMoeCacheMiB() + " MiB");
        kvCache.printInfo();
        System.out.println("=".repeat(60));
        System.out.println("\n\n");
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        
        try {
            decoder.close();
            // Free the context
            LlamaBindings.llama_free.invoke(ctx);
            // Only after the context that uses it
            if (threadPool != null) BackendBindings.freeThreadPool(threadPool);
        } catch (Throwable t) {
            // Log but don't throw - we're in cleanup
            System.err.println("Warning: Failed to free context: " + t.getMessage());
        } finally {
            // Always close the arena
            contextArena.close();
        }
    }
    
    /**
     * Checks if this context has been closed.
     *
     * @return true if close() has been called
     */
    public boolean isClosed() {
        return closed.get();
    }
    
    /**
     * Ensures this context is not closed.
     *
     * @throws IllegalStateException if context is closed
     */
    private void ensureNotClosed() {
        if (closed.get()) {
            throw new IllegalStateException("Context has been closed");
        }
    }
}