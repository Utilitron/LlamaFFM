package ffm.llama.session;

import ffm.llama.batch.BatchFactory;
import ffm.llama.batch.DefaultBatchFactory;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.exception.InferenceException;
import ffm.llama.model.*;
import ffm.llama.multimodal.MediaPrompt;
import ffm.llama.multimodal.MultimodalProjector;
import ffm.llama.context.state.CachedContextState;
import ffm.llama.context.state.ContextStateManager;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult.FinishReason;
import ffm.llama.session.metrics.SessionMetrics;
import ffm.llama.session.strategy.ContextStrategy;
import ffm.llama.utils.Utf8StreamDecoder;

import java.util.Arrays;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.function.Predicate;

/**
 * High-level orchestration for LLM generation.
 * Composes model, context, sampler, and context strategy into
 * a reusable execution loop.
 */
public class GenerationSession implements AutoCloseable {
    
    private static final int DECODE_ABORTED = 2;
    
    private final LlamaModel model;
    private final LlamaContext context;
    private final LlamaSampler sampler;
    private final ContextStrategy contextStrategy;
    private final SessionMetrics metrics;
    private final SessionConfig config;
    private final StateSerializer stateSerializer;
    private final BatchFactory batchFactory;
    
    private int[] cachedTokens;
    private int cachePosition;
    private int promptTokens;
    private boolean readyToSample;
    private boolean closed;
    
    private GenerationSession(Builder builder) {
        this.model = builder.model;
        this.context = builder.context;
        this.sampler = builder.sampler;
        this.contextStrategy = builder.contextStrategy;
        this.config = builder.config;
        this.stateSerializer = builder.stateSerializer;
        this.batchFactory = builder.batchFactory;
        this.metrics = new SessionMetrics();
        
        this.cachedTokens = new int[0];
        this.cachePosition = 0;
        this.closed = false;
        
        if (sampler.isGpuSampling()) context.setSampler(0, sampler);
    }
    
    public static Builder builder() {
        return new Builder();
    }
    
    /**
     * Prefill the context with a prompt that holds images or audio, after any text already in it.
     * The projector must belong to this session's model. Models that read images with non-causal
     * attention, such as Gemma 3, need the context's physical batch size to hold a whole image.
     *
     * @return the number of positions that the prompt took
     * @throws IllegalStateException if the session is closed, or the prompt does not fit
     */
    public int prefill(MultimodalProjector projector, MediaPrompt prompt) {
        ensureNotClosed();
        if (projector.getModel() != model) throw new IllegalArgumentException("The projector belongs to another model");
        if (model.hasEncoder()) throw new IllegalStateException("Models with an encoder cannot take images or audio");
        
        int positions = prompt.getPositionCount();
        int contextSize = context.getModelConfig().getContextSize();
        if (cachePosition + Math.max(positions, prompt.getTokenCount()) > contextSize) {
            throw new IllegalStateException(String.format("Prefill would exceed context window: position=%d + positions=%d > context=%d",
                    cachePosition, positions, contextSize));
        }
        
        long startNanos = System.nanoTime();
        // Media take positions without tokens; -1 keeps them apart from any real token
        int[] tokens = new int[positions];
        Arrays.fill(tokens, -1);
        int at = 0;
        for (MediaPrompt.Chunk chunk : prompt.getChunks()) {
            if (chunk.type() == MediaPrompt.ChunkType.TEXT) System.arraycopy(chunk.tokens(), 0, tokens, at, chunk.tokens().length);
            at += chunk.positionCount();
        }
        sampler.acceptPrompt(Arrays.stream(tokens).filter(t -> t >= 0).toArray());
        
        int next = projector.evaluate(context, prompt, cachePosition, 0, true);
        cachedTokens = appendTokens(cachedTokens, Arrays.copyOf(tokens, next - cachePosition));
        int taken = next - cachePosition;
        cachePosition = next;
        if (promptTokens == 0) promptTokens = cachePosition;
        readyToSample = true;
        metrics.recordPrefill(prompt.getTokenCount(), System.nanoTime() - startNanos);
        return taken;
    }
    
    /**
     * Prefill the context with initial tokens (system prompt + user input).
     * Uses efficient batched processing.
     * A model with an encoder, such as T5, reads one whole input. Reset the session before the next one.
     *
     * @param tokens Initial tokens to cache
     * @return Number of tokens successfully prefilled
     * @throws IllegalStateException if session is closed or context overflow would occur
     */
    public int prefill(int[] tokens) {
        ensureNotClosed();
        
        if (tokens.length == 0) {
            return 0;
        }
        
        // Check context overflow before attempting prefill
        int contextSize = context.getModelConfig().getContextSize();
        if (cachePosition + tokens.length > contextSize) {
            throw new IllegalStateException(String.format("Prefill would exceed context window: position=%d + tokens=%d > context=%d", cachePosition, tokens.length, contextSize));
        }
        
        boolean encoder = model.hasEncoder();
        if (encoder && cachePosition > 0) {
            throw new IllegalStateException("A model with an encoder reads its input in one go. Reset the session first");
        }
        
        long startNanos = System.nanoTime();
        
        try {
            // The repetition penalties cover the prompt too. On the GPU they already run during the decode
            sampler.acceptPrompt(tokens);
            
            if (encoder) {
                encode(tokens);
                cachedTokens = new int[]{model.getDecoderStartToken()};
                cachePosition = 1;
                promptTokens = 1;
                readyToSample = true;
                metrics.recordPrefill(tokens.length, System.nanoTime() - startNanos);
                return tokens.length;
            }
            
            int batchSize = context.getModelConfig().getBatchSize();
            int processed = 0;
            
            // Process in batches for efficiency
            while (processed < tokens.length) {
                int chunkSize = Math.min(batchSize, tokens.length - processed);
                int[] chunk = new int[chunkSize];
                System.arraycopy(tokens, processed, chunk, 0, chunkSize);
                
                boolean isLastChunk = (processed + chunkSize >= tokens.length);
                
                try (LlamaBatch batch = batchFactory.createPrefillBatch(chunk, cachePosition + processed, isLastChunk)) {
                    int result = context.decoder().decode(batch);
                    if (result != 0) {
                        throw new InferenceException("Prefill decode failed with code: " + result);
                    }
                }
                
                processed += chunkSize;
            }
            
            // Update session state
            cachedTokens = appendTokens(cachedTokens, tokens);
            cachePosition += processed;
            if (promptTokens == 0) promptTokens = cachePosition;
            readyToSample = true;
            
            long elapsedNanos = System.nanoTime() - startNanos;
            metrics.recordPrefill(processed, elapsedNanos);
            
            if (config.verbose()) {
                double tokensPerSec = (processed * 1_000_000_000.0) / elapsedNanos;
                System.out.printf("[Session] Prefilled %d tokens in %.2fms (%.1f tok/s)%n", processed, elapsedNanos / 1_000_000.0, tokensPerSec);
            }
            
            return processed;
            
        } catch (Exception e) {
            throw new InferenceException("Prefill failed", e);
        }
    }
    
    /** The encoder reads the input, and the decoder starts a new text that looks at the result */
    private void encode(int[] tokens) {
        try (LlamaBatch input = batchFactory.createPrefillBatch(tokens, 0, false);
             LlamaBatch start = batchFactory.createDecodeBatch(model.getDecoderStartToken(), 0)) {
            int result = context.decoder().encode(input);
            if (result == 0) result = context.decoder().decode(start);
            if (result != 0) throw new InferenceException("Encoding failed with code: " + result);
        }
    }
    
    /**
     * Generate tokens using the configured sampling strategy.
     * Automatically handles context management via the ContextStrategy.
     * When the strategy discards old tokens, the first prefill (system prompt and question) is kept.
     * Generation ends early if the context is full and the model does not support discarding tokens.
     *
     * @param callback  Called for each generated token (as string). The string is empty for a token that
     *                  ends in the middle of a character; the token that completes it brings the whole character.
     * @param maxTokens Maximum tokens to generate (0 = unlimited, until EOS)
     * @return Number of tokens generated
     * @throws IllegalStateException if nothing was prefilled since the session started, was reset or was restored
     */
    public int generate(Consumer<String> callback, int maxTokens) {
        return generateWhile(text -> {
            callback.accept(text);
            return true;
        }, maxTokens).generatedTokens();
    }
    
    /**
     * Like {@link #generate}, but the callback can end generation, and the result says why it ended.
     *
     * @param callback  Called for each generated token like in {@link #generate}. Returns false to stop after this token.
     * @param maxTokens Maximum tokens to generate (0 = unlimited, until EOS)
     * @return The token counts and the reason generation ended. The prompt tokens are all tokens prefilled since
     *         the session started or was reset.
     * @throws IllegalStateException if nothing was prefilled since the session started, was reset or was restored
     */
    public GenerationResult generateWhile(Predicate<String> callback, int maxTokens) {
        ensureNotClosed();
        // llama.cpp aborts the process when there is no decoded token to sample after
        if (!readyToSample) {
            throw new IllegalStateException("Prefill at least one token before generating");
        }
        
        long startNanos = System.nanoTime();
        int generated = 0;
        FinishReason finishReason = FinishReason.MAX_TOKENS;
        Utf8StreamDecoder decoder = new Utf8StreamDecoder();
        
        try {
            while (maxTokens == 0 || generated < maxTokens) {
                // Check if context management is needed
                if (contextStrategy.needsManagement(cachePosition, context) && !handleContextManagement()) {
                    if (config.verbose()) System.out.println("[Session] Context full, and this model cannot discard old tokens");
                    finishReason = FinishReason.CONTEXT_FULL;
                    break;
                }
                
                // Sample next token
                int nextToken = sampler.sample(context, -1);
                
                // Check for termination
                if (isTerminalToken(nextToken)) {
                    if (config.verbose()) {
                        System.out.printf("[Session] EOS token %d at position %d%n", nextToken, cachePosition);
                    }
                    finishReason = FinishReason.END_OF_GENERATION;
                    break;
                }
                
                // Convert token to text and invoke callback
                boolean proceed = callback.test(decoder.decode(model.tokenToBytes(nextToken)));
                
                // Decode token and update KV cache
                try (LlamaBatch batch = batchFactory.createDecodeBatch(nextToken, cachePosition)) {
                    int result = context.decoder().decode(batch);
                    if (result == DECODE_ABORTED) {
                        // The text has the token, but there is nothing to sample the next one from
                        readyToSample = false;
                        finishReason = FinishReason.CALLBACK;
                        generated++;
                        break;
                    }
                    if (result != 0) {
                        throw new InferenceException("Decode failed at position " + cachePosition + " with code: " + result);
                    }
                }
                
                cachePosition++;
                generated++;
                
                if (!proceed) {
                    finishReason = FinishReason.CALLBACK;
                    break;
                }
            }
            
            // Generation can end in the middle of a character
            String rest = decoder.finish();
            if (!rest.isEmpty() && finishReason != FinishReason.CALLBACK) callback.test(rest);
            
            long elapsedNanos = System.nanoTime() - startNanos;
            metrics.recordGeneration(generated, elapsedNanos);
            
            if (config.verbose()) {
                double tokensPerSec = (generated * 1_000_000_000.0) / elapsedNanos;
                System.out.printf("[Session] Generated %d tokens in %.2fms (%.1f tok/s)%n", generated, elapsedNanos / 1_000_000.0, tokensPerSec);
            }
            
            return new GenerationResult(metrics.getPrefillTokens(), generated, finishReason);
            
        } catch (Exception e) {
            throw new InferenceException("Generation failed after " + generated + " tokens", e);
        }
    }
    
    /**
     * Generate to a string (convenience method).
     *
     * @param maxTokens Maximum tokens to generate
     * @return Generated text
     */
    public String generateToString(int maxTokens) {
        StringBuilder result = new StringBuilder();
        generate(result::append, maxTokens);
        return result.toString();
    }
    
    /**
     * Clear the KV cache and reset position.
     * Useful for starting a new generation with the same session.
     */
    public void reset() {
        ensureNotClosed();
        context.kvCache().clearKvCache();
        sampler.resetHistory();
        cachedTokens = new int[0];
        cachePosition = 0;
        promptTokens = 0;
        readyToSample = false;
        metrics.reset();
    }
    
    /**
     * Get current cache position.
     */
    public int getCachePosition() {
        return cachePosition;
    }
    
    /**
     * Get session metrics.
     */
    public SessionMetrics getMetrics() {
        return metrics;
    }
    
    /**
     * Take a snapshot of the current KV cache state.
     * Returns null if snapshot fails.
     */
    public CachedContextState snapshot() {
        ensureNotClosed();
        return stateSerializer.snapshot(model, context, context.getModelConfig()).orElse(null);
    }
    
    /**
     * Restore from a cached state.
     *
     * @param state Previously captured state
     * @return true if restore succeeded
     */
    public boolean restore(CachedContextState state) {
        ensureNotClosed();
        
        boolean success = stateSerializer.restoreContext(context, state);
        if (success) {
            // Update session state to match restored context
            this.cachePosition = state.getNTokens();
            this.promptTokens = 0;
            this.readyToSample = false; // The state holds no logits
            this.cachedTokens = new int[0]; // Unknown tokens - state only stores position
            
            if (config.verbose()) {
                System.out.printf("[Session] Restored KV cache: %.2f MB, %d tokens%n",
                        state.getSizeMB(), state.getNTokens());
            }
        }
        
        return success;
    }
    
    @Override
    public void close() {
        if (!closed) {
            if (sampler != null) {
                sampler.close();
            }
            closed = true;
        }
    }
    
    private void ensureNotClosed() {
        if (closed) {
            throw new IllegalStateException("Session is closed");
        }
    }
    
    private static int[] appendTokens(int[] cached, int[] tokens) {
        int[] all = Arrays.copyOf(cached, cached.length + tokens.length);
        System.arraycopy(tokens, 0, all, cached.length, tokens.length);
        return all;
    }
    
    private boolean isTerminalToken(int token) {
        return model.isEndOfGeneration(token);
    }
    
    /**
     * @return false if the context is full and no room could be made
     */
    private boolean handleContextManagement() {
        ContextStrategy.ManagementAction action = contextStrategy.manage(cachePosition, cachedTokens, context);
        
        switch (action.type()) {
            case SHIFT_LEFT -> {
                return shiftContext(action.parameter());
            }
            case CLEAR_CACHE -> {
                context.kvCache().clearKvCache();
                metrics.recordContextClear();
                cachePosition = 0;
                promptTokens = 0;
                cachedTokens = new int[0];
                
                if (config.verbose()) {
                    System.out.println("[Session] Context cleared");
                }
            }
            case NONE -> { /* nothing */ }
        }
        return true;
    }
    
    /**
     * Discard old tokens but keep the prompt, without which the model loses track and repeats itself.
     *
     * @param keepTokens Number of tokens to keep in total
     * @return false if the context is full and no room could be made
     */
    private boolean shiftContext(int keepTokens) {
        int contextSize = context.getModelConfig().getContextSize();
        boolean full = cachePosition >= contextSize;
        
        // Wait until enough was generated to be worth discarding
        if (!full && cachePosition - promptTokens < contextSize / 4) return true;
        if (!context.kvCache().canShift()) return !full;
        
        // A prompt that nearly fills the context cannot be kept whole
        int start = promptTokens <= contextSize * 3 / 4 ? promptTokens : contextSize / 4;
        int count = Math.min(cachePosition - keepTokens, (cachePosition - start) / 2);
        if (count <= 0) return !full;
        
        context.kvCache().discardTokens(start, count);
        metrics.recordContextShift();
        cachePosition -= count;
        promptTokens = start;
        
        int end = Math.min(start + count, cachedTokens.length);
        if (start < end) {
            int[] kept = Arrays.copyOf(cachedTokens, cachedTokens.length - (end - start));
            System.arraycopy(cachedTokens, end, kept, start, cachedTokens.length - end);
            cachedTokens = kept;
        }
        
        if (config.verbose()) {
            System.out.printf("[Session] Context shifted: removed %d tokens, position now %d%n", count, cachePosition);
        }
        return true;
    }
    
    public static class Builder {
        private LlamaModel model;
        private LlamaContext context;
        private LlamaSampler sampler;
        private ContextStrategy contextStrategy;
        private SessionConfig config = SessionConfig.defaults();
        private StateSerializer stateSerializer = new DefaultStateSerializer();
        private BatchFactory batchFactory = new DefaultBatchFactory();
        
        public Builder model(LlamaModel model) {
            this.model = model;
            return this;
        }
        
        public Builder context(LlamaContext context) {
            this.context = context;
            return this;
        }
        
        public Builder sampler(LlamaSampler.SamplerConfig samplerConfig) {
            this.sampler = new LlamaSampler(samplerConfig, model.vocabPtr());
            return this;
        }
        
        public Builder sampler(LlamaSampler sampler) {
            this.sampler = sampler;
            return this;
        }
        
        public Builder contextStrategy(ContextStrategy strategy) {
            this.contextStrategy = strategy;
            return this;
        }
        
        public Builder config(SessionConfig config) {
            this.config = config;
            return this;
        }
        
        public Builder verbose(boolean verbose) {
            this.config = SessionConfig.builder()
                    .verbose(verbose)
                    .build();
            return this;
        }
        
        public Builder stateSerializer(StateSerializer stateSerializer) {
            this.stateSerializer = stateSerializer;
            return this;
        }
        
        public Builder batchFactory(BatchFactory batchFactory) {
            this.batchFactory = batchFactory;
            return this;
        }
        
        public GenerationSession build() {
            if (model == null) {
                throw new IllegalStateException("Model is required");
            }
            if (context == null) {
                throw new IllegalStateException("Context is required");
            }
            // Such a context produces embeddings instead of logits, and sampling would end the JVM
            if (context.getModelConfig() != null && context.getModelConfig().isEmbeddings()) {
                throw new IllegalStateException("The model was loaded for embeddings and cannot generate text. Load it with embeddings(false)");
            }
            if (sampler == null) {
                // Default to greedy sampling
                sampler = new LlamaSampler(LlamaSampler.SamplerConfig.greedy(), model.vocabPtr());
            }
            if (contextStrategy == null) {
                // Default to sliding window with 50% keep ratio
                contextStrategy = ContextStrategy.slidingWindow(context.getModelConfig().getContextSize());
            }
            
            return new GenerationSession(this);
        }
    }
    
    /**
     * Production adapter that delegates to the static ContextStateManager.
     */
    private static class DefaultStateSerializer implements StateSerializer {
        @Override
        public Optional<CachedContextState> snapshot(LlamaModel model, LlamaContext context, ModelConfig config) {
            return ContextStateManager.snapshotContext(model, context, config);
        }
        
        @Override
        public boolean restoreContext(LlamaContext context, CachedContextState state) {
            return ContextStateManager.restoreContext(context, state);
        }
    }
}