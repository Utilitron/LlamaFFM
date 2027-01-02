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
import ffm.llama.speculative.Drafter;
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
    
    /** Less text than this is not worth a checkpoint. Longer than the start of an answer in any template */
    private static final int CHECKPOINT_DISTANCE = 32;
    
    private final LlamaModel model;
    private final LlamaContext context;
    private final LlamaSampler sampler;
    private final ContextStrategy contextStrategy;
    private final SessionMetrics metrics;
    private final SessionConfig config;
    private final StateSerializer stateSerializer;
    private final BatchFactory batchFactory;
    
    /** The tokens in the KV cache, as far as they are known */
    private final PromptCache cache;
    private final Drafter drafter;
    private final int maxDraftTokens;
    /** Where in the last batch the logits for the next token are */
    private int sampleIndex = -1;
    private int cachePosition;
    private int promptTokens;
    private int reusedTokens;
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
        this.drafter = builder.drafter;
        this.maxDraftTokens = builder.maxDraftTokens;
        
        this.cache = builder.promptCache != null ? builder.promptCache : new PromptCache(context);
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
        for (int i = 0; i < next - cachePosition; i++) cache.append(i < tokens.length ? tokens[i] : -1);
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
                cache.append(model.getDecoderStartToken());
                sampleIndex = -1;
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
            for (int token : tokens) cache.append(token);
            sampleIndex = -1;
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
            cache.invalidate();
            throw new InferenceException("Prefill failed", e);
        }
    }
    
    /**
     * Start a new text with this prompt, like {@link #reset} and {@link #prefill(int[])}, but keep what the context
     * already holds of it. In a chat, where each prompt repeats the conversation, only the new messages are read.
     * <p>
     * The answer can differ slightly from one after a reset, because of rounding differences of batched computation.
     *
     * @param tokens The whole prompt
     * @return The number of tokens that did not have to be read again
     * @throws IllegalStateException if the session is closed, or the prompt does not fit
     */
    public int replacePrompt(int[] tokens) {
        ensureNotClosed();
        int contextSize = context.getModelConfig().getContextSize();
        if (tokens.length > contextSize) {
            throw new IllegalStateException(String.format("Prompt exceeds context window: %d > %d", tokens.length, contextSize));
        }
        if (tokens.length == 0 || model.hasEncoder()) {
            reset();
            prefill(tokens);
            return 0;
        }
        
        int common = cache.commonPrefix(tokens);
        int reused = cache.rewind(tokens);
        restart(reused);
        sampler.acceptPrompt(Arrays.copyOf(tokens, reused));
        
        int read = reused;
        if (cache.needsCheckpoints()) {
            // Two prompts parted at the first, so a third may too, such as after a system prompt. The second is before
            // the start of the answer, which templates write another way once the answer is part of the conversation
            for (int stop : new int[]{common, tokens.length - CHECKPOINT_DISTANCE}) {
                if (stop - read < CHECKPOINT_DISTANCE || tokens.length - stop < CHECKPOINT_DISTANCE) continue;
                prefill(Arrays.copyOfRange(tokens, read, stop));
                cache.checkpoint();
                read = stop;
            }
        }
        prefill(Arrays.copyOfRange(tokens, read, tokens.length));
        promptTokens = tokens.length;
        cache.promptRead();
        return reused;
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
            if (drafter != null) {
                int[] outcome = generateSpeculative(callback, maxTokens, decoder);
                generated = outcome[0];
                finishReason = FinishReason.values()[outcome[1]];
            } else while (maxTokens == 0 || generated < maxTokens) {
                // Check if context management is needed
                if (contextStrategy.needsManagement(cachePosition, context) && !handleContextManagement()) {
                    if (config.verbose()) System.out.println("[Session] Context full, and this model cannot discard old tokens");
                    finishReason = FinishReason.CONTEXT_FULL;
                    break;
                }
                
                // Sample next token
                int nextToken = sampler.sample(context, sampleIndex);
                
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
                
                cache.append(nextToken);
                sampleIndex = -1;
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
            
            return new GenerationResult(reusedTokens + metrics.getPrefillTokens(), generated, finishReason, reusedTokens);
            
        } catch (Exception e) {
            cache.invalidate();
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
        cache.clear();
        restart(0);
    }
    
    private void restart(int position) {
        sampler.resetHistory();
        sampleIndex = -1;
        cachePosition = position;
        reusedTokens = position;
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
            this.reusedTokens = 0;
            this.cache.invalidate(); // Unknown tokens - state only stores position
            this.sampleIndex = -1;
            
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
    
    /**
     * Generate with guesses of the drafter, which the model checks in one batch
     *
     * @return The number of generated tokens, and the ordinal of the finish reason
     */
    private int[] generateSpeculative(Predicate<String> callback, int maxTokens, Utf8StreamDecoder decoder) throws Exception {
        int generated = 0;
        FinishReason reason = FinishReason.MAX_TOKENS;
        int contextSize = context.getModelConfig().getContextSize();
        int next = sampler.sample(context, sampleIndex);
        while (maxTokens == 0 || generated < maxTokens) {
            if (contextStrategy.needsManagement(cachePosition, context) && !handleContextManagement()) {
                reason = FinishReason.CONTEXT_FULL;
                break;
            }
            if (isTerminalToken(next)) {
                reason = FinishReason.END_OF_GENERATION;
                break;
            }
            boolean proceed = callback.test(decoder.decode(model.tokenToBytes(next)));
            generated++;
            
            int limit = proceed ? Math.min(maxDraftTokens, contextSize - cachePosition - 1) : 0;
            if (maxTokens > 0) limit = Math.min(limit, maxTokens - generated);
            int[] draft = new int[0];
            if (limit > 0) {
                // Images and audio have no tokens, so a drafter sees only the text after the last of them
                int from = cache.count();
                while (from > 0 && cache.token(from - 1) >= 0) from--;
                int[] history = Arrays.copyOf(cache.tokens(from), cache.count() - from + 1);
                history[history.length - 1] = next;
                draft = drafter.draft(history, limit);
                if (draft.length > limit) draft = Arrays.copyOf(draft, limit);
            }
            
            int start = cachePosition;
            try (LlamaBatch batch = LlamaBatch.create(draft.length + 1)) {
                batch.add(next, start, 0, true);
                for (int i = 0; i < draft.length; i++) batch.add(draft[i], start + 1 + i, 0, true);
                int result = context.decoder().decode(batch);
                if (result == DECODE_ABORTED) {
                    dropFrom(start + 1, start + 1 + draft.length);
                    cache.append(next);
                    cachePosition++;
                    readyToSample = false;
                    return new int[]{generated, FinishReason.CALLBACK.ordinal()};
                }
                if (result != 0) throw new InferenceException("Decode failed at position " + start + " with code: " + result);
            }
            cache.append(next);
            cachePosition++;
            sampleIndex = 0;
            if (!proceed) {
                reason = FinishReason.CALLBACK;
                break;
            }
            if (maxTokens > 0 && generated >= maxTokens) break;
            
            // The sample at batch index i follows batch[i], and is right if it is the guess batch[i + 1]
            int accepted = 0;
            boolean stop = false;
            next = -1;
            for (int i = 0; i <= draft.length; i++) {
                int token = sampler.sample(context, i);
                if (i == draft.length || token != draft[i]) {
                    next = token;
                    break;
                }
                accepted++;
                if (isTerminalToken(token)) {
                    // Not part of the text, as without guessing. The same logits give it again
                    accepted--;
                    reason = FinishReason.END_OF_GENERATION;
                    stop = true;
                    break;
                }
                proceed = callback.test(decoder.decode(model.tokenToBytes(token)));
                generated++;
                cache.append(token);
                cachePosition++;
                sampleIndex = i + 1;
                if (!proceed) {
                    reason = FinishReason.CALLBACK;
                    stop = true;
                    break;
                }
                if (maxTokens > 0 && generated >= maxTokens) {
                    stop = true;
                    break;
                }
            }
            drafter.accepted(draft.length, accepted);
            dropFrom(cachePosition, start + 1 + draft.length);
            if (stop) break;
        }
        return new int[]{generated, reason.ordinal()};
    }
    
    /** Take tokens from this position on out of the cache */
    private void dropFrom(int position, int end) {
        if (position >= end) return;
        if (!context.kvCache().removeKvCacheTokens(0, position, -1)) {
            throw new InferenceException("Could not take rejected guesses out of the cache");
        }
    }
    
    private boolean isTerminalToken(int token) {
        return model.isEndOfGeneration(token);
    }
    
    /**
     * @return false if the context is full and no room could be made
     */
    private boolean handleContextManagement() {
        ContextStrategy.ManagementAction action = contextStrategy.manage(cachePosition, cache.tokens(0), context);
        
        switch (action.type()) {
            case SHIFT_LEFT -> {
                return shiftContext(action.parameter());
            }
            case CLEAR_CACHE -> {
                cache.clear();
                metrics.recordContextClear();
                cachePosition = 0;
                promptTokens = 0;
                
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
        cache.discard(start, count);
        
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
        private Drafter drafter;
        private int maxDraftTokens;
        private PromptCache promptCache;
        
        public Builder model(LlamaModel model) {
            this.model = model;
            return this;
        }
        
        public Builder context(LlamaContext context) {
            this.context = context;
            return this;
        }
        
        /** The grammar of {@code ModelConfig.jsonSchema}, for samplers without a grammar of their own */
        private static LlamaSampler.LlamaGrammar schemaGrammar(LlamaModel model) {
            ModelConfig config = model.getModelConfig();
            if (config == null || !config.isEnableGrammar() || config.getJsonSchema() == null) return null;
            return LlamaSampler.LlamaGrammar.fromJsonSchema(config.getJsonSchema());
        }
        
        public Builder sampler(LlamaSampler.SamplerConfig samplerConfig) {
            this.sampler = new LlamaSampler(samplerConfig, model.vocabPtr(), schemaGrammar(model));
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
        
        /**
         * Guess tokens ahead and check them with the model in one batch, which makes generation faster when the
         * guesses are often right (speculative decoding). The session does not close the drafter.
         *
         * @param drafter        Such as a {@link ffm.llama.speculative.DraftModelDrafter} or an {@link ffm.llama.speculative.NgramDrafter}
         * @param maxDraftTokens The most tokens to guess at once, such as 16
         */
        public Builder drafter(Drafter drafter, int maxDraftTokens) {
            if (drafter != null && maxDraftTokens < 1) throw new IllegalArgumentException("maxDraftTokens must be at least 1");
            this.drafter = drafter;
            this.maxDraftTokens = maxDraftTokens;
            return this;
        }
        
        /**
         * What earlier sessions left in the context, for {@link GenerationSession#replacePrompt}. Without it, the
         * session only knows its own text.
         */
        public Builder promptCache(PromptCache promptCache) {
            this.promptCache = promptCache;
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
            if (promptCache != null && promptCache.context() != context) {
                throw new IllegalStateException("The prompt cache belongs to another context");
            }
            // Such a context produces embeddings instead of logits, and sampling would end the JVM
            if (context.getModelConfig() != null && context.getModelConfig().isEmbeddings()) {
                throw new IllegalStateException("The model was loaded for embeddings and cannot generate text. Load it with embeddings(false)");
            }
            if (drafter != null) {
                ModelArchitecture architecture = model.getArchitecture();
                // Rejected guesses are taken out of the cache again, which these cannot do
                if (architecture.recurrent() || architecture.hybrid() || model.hasEncoder()) {
                    throw new IllegalStateException("Speculative decoding needs a model whose cache can drop tokens, not a recurrent, hybrid or encoder model");
                }
                if (sampler != null && sampler.isGpuSampling()) {
                    throw new IllegalStateException("Speculative decoding does not work with gpuSampling");
                }
            }
            if (sampler == null) {
                // Default to greedy sampling
                sampler = new LlamaSampler(LlamaSampler.SamplerConfig.greedy(), model.vocabPtr(), schemaGrammar(model));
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