package ffm.llama.sampling;

import ffm.llama.grammar.JsonSchemaGrammar;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.context.LlamaContext;
import ffm.llama.utils.NativeCalls;

import java.lang.foreign.Arena;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Sampler for token generation with configurable sampling strategies
 * Supports every sampler in llama.cpp's llama.h. They run in this order, and only those that are set are added:
 * grammar, logit bias, repetition penalties, DRY, temperature, top-n-sigma, top-k, typical-p, top-p, min-p,
 * infill, XTC, dynamic temperature, and last the one that picks the token: greedy, random, Mirostat or adaptive-p.
 */
public class LlamaSampler implements AutoCloseable {
    
    private final MemorySegment samplerChain;
    private final MemorySegment vocabPtr;
    private MemorySegment grammarSampler;
    /** The tokens the grammar reads before the output, again after each reset */
    private int[] grammarPrefill = new int[0];
    
    /** Samplers that look at the tokens so far, including the prompt */
    private final List<MemorySegment> historySamplers = new ArrayList<>();
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final boolean gpuSampling;
    private LlamaContext attachedTo;
    
    /**
     * Create a sampler with default greedy strategy
     */
    public LlamaSampler() {
        this(SamplerConfig.greedy(), null);
    }
    
    /**
     * Create a sampler with custom configuration
     */
    public LlamaSampler(SamplerConfig config, MemorySegment vocabPtr) {
        this(config, vocabPtr, null);
    }
    
    /**
     * @param defaultGrammar Used when the configuration has no grammar, such as the JSON schema of a model's
     *                       {@code ModelConfig}. May be null
     */
    public LlamaSampler(SamplerConfig config, MemorySegment vocabPtr, LlamaGrammar defaultGrammar) {
        this.vocabPtr = vocabPtr;
        LlamaGrammar grammar = config.grammar != null ? config.grammar : defaultGrammar;
        this.gpuSampling = config.gpuSampling;

        // Use confined arena for parameter allocation during construction
        // Arena is closed after initialization since params are only needed during setup
        try (Arena samplerArena = Arena.ofConfined()) {
            // Get default sampler chain params
            MemorySegment chainParams = samplerArena.allocate(LlamaBindings.SAMPLER_CHAIN_PARAMS_LAYOUT);
            MemorySegment defaultParams = (MemorySegment) LlamaBindings.llama_sampler_chain_default_params.invoke(samplerArena);
            
            // Copy returned struct to our arena
            MemorySegment.copy(defaultParams, 0, chainParams, 0, LlamaBindings.SAMPLER_CHAIN_PARAMS_LAYOUT.byteSize());
            
            // Initialize sampler chain
            this.samplerChain = (MemorySegment) LlamaBindings.llama_sampler_chain_init.invoke(chainParams);
            
            if (samplerChain.equals(MemorySegment.NULL)) {
                throw new RuntimeException("Failed to initialize sampler chain");
            }
            
            // Add samplers based on configuration
            try {
                buildSamplerChain(config, grammar);
            } catch (Throwable t) {
                close();
                throw t;
            }
            
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to create sampler", t);
        }
    }
    
    /**
     * Build the sampler chain based on configuration
     */
    private void buildSamplerChain(SamplerConfig config, LlamaGrammar grammar) throws Throwable {
        // The grammar goes first: top-k and top-p could otherwise remove every token it allows
        if (grammar != null) {
            requireVocab("A grammar");
            grammarSampler = add(createGrammarSampler(grammar));
        }
        
        addLogitBias(config);
        
        // Mirostat replaces the samplers that narrow down the choice, as in llama.cpp's own programs
        if (config.mirostat != null) {
            addTemperature(config.temperature);
            Mirostat mirostat = config.mirostat;
            if (mirostat.version() == 1) {
                requireVocab("Mirostat 1");
                add(LlamaBindings.llama_sampler_init_mirostat.invoke(vocabSize(), config.seed, mirostat.tau(), mirostat.eta(), 100));
            } else {
                add(LlamaBindings.llama_sampler_init_mirostat_v2.invoke(config.seed, mirostat.tau(), mirostat.eta()));
            }
            return;
        }
        
        if (config.penalties != null) {
            requireVocab("A repetition penalty");
            Penalties penalties = config.penalties;
            historySamplers.add(add(LlamaBindings.llama_sampler_init_penalties.invoke(
                    vocabSize(), penalties.lastN(), penalties.repeat(), penalties.frequency(), penalties.presence())));
        }
        
        if (config.dry != null) {
            requireVocab("DRY");
            historySamplers.add(add(createDrySampler(config.dry)));
        }
        
        // Dynamic temperature is set from the candidates that are left, so it runs after the filters
        if (config.dynamicTemperature == null) addTemperature(config.temperature);
        
        if (config.topNSigma > 0.0f) {
            add(LlamaBindings.llama_sampler_init_top_n_sigma.invoke(config.topNSigma));
        }
        
        // Apply top-k filtering
        if (config.topK > 0) {
            add(LlamaBindings.llama_sampler_init_top_k.invoke(config.topK));
        }
        
        if (config.typicalP < 1.0f) {
            add(LlamaBindings.llama_sampler_init_typical.invoke(config.typicalP, 1L));
        }
        
        // Apply top-p (nucleus) sampling
        if (config.topP < 1.0f) {
            add(LlamaBindings.llama_sampler_init_top_p.invoke(config.topP, 1L));
        }
        
        // Apply min-p sampling
        if (config.minP > 0.0f) {
            add(LlamaBindings.llama_sampler_init_min_p.invoke(config.minP, 1L));
        }
        
        if (config.infill) {
            requireVocab("Infill");
            add(LlamaBindings.llama_sampler_init_infill.invoke(vocabPtr));
        }
        
        if (config.xtc != null) {
            add(LlamaBindings.llama_sampler_init_xtc.invoke(config.xtc.probability(), config.xtc.threshold(), 1L, config.seed));
        }
        
        if (config.dynamicTemperature != null) {
            DynamicTemperature dynamic = config.dynamicTemperature;
            add(LlamaBindings.llama_sampler_init_temp_ext.invoke(config.temperature, dynamic.range(), dynamic.exponent()));
        }
        
        // Final sampler - the one that picks the token
        if (config.adaptiveP != null) {
            add(LlamaBindings.llama_sampler_init_adaptive_p.invoke(config.adaptiveP.target(), config.adaptiveP.decay(), config.seed));
        } else if (config.greedy) {
            add(LlamaBindings.llama_sampler_init_greedy.invoke());
        } else {
            add(LlamaBindings.llama_sampler_init_dist.invoke(config.seed));
        }
    }
    
    /**
     * Add a sampler to the chain, which then owns it
     */
    private MemorySegment add(Object created) throws Throwable {
        MemorySegment sampler = (MemorySegment) created;
        if (sampler.equals(MemorySegment.NULL)) throw new IllegalStateException("llama.cpp could not create a sampler");
        LlamaBindings.llama_sampler_chain_add.invoke(samplerChain, sampler);
        return sampler;
    }
    
    private void addTemperature(float temperature) throws Throwable {
        // Apply temperature (if not 1.0)
        if (Math.abs(temperature - 1.0f) > 0.01f) add(LlamaBindings.llama_sampler_init_temp.invoke(temperature));
    }
    
    private MemorySegment createGrammarSampler(LlamaGrammar grammar) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment root = arena.allocateFrom(grammar.rootRule());
            MemorySegment gbnf = arena.allocateFrom(grammar.gbnf());
            
            MemorySegment sampler;
            if (grammar.isLazy()) {
                List<String> patterns = new ArrayList<>(grammar.triggerWords().stream().map(LlamaSampler::escapeRegex).toList());
                patterns.addAll(grammar.triggerPatterns());
                int[] tokens = grammar.triggerTokens().stream().mapToInt(Integer::intValue).toArray();
                sampler = (MemorySegment) LlamaBindings.llama_sampler_init_grammar_lazy_patterns.invoke(vocabPtr, gbnf, root,
                        stringArray(arena, patterns), (long) patterns.size(),
                        arena.allocateFrom(ValueLayout.JAVA_INT, tokens), (long) tokens.length);
            } else {
                sampler = (MemorySegment) LlamaBindings.llama_sampler_init_grammar.invoke(vocabPtr, gbnf, root);
            }
            if (sampler.equals(MemorySegment.NULL)) {
                throw new IllegalArgumentException("Invalid grammar: " + grammar.gbnf());
            }
            if (!grammar.isLazy() && !grammar.prefill().isEmpty()) {
                try {
                    grammarPrefill = prefillTokens(grammar.prefill());
                    for (int token : grammarPrefill) LlamaBindings.llama_sampler_accept.invoke(sampler, token);
                } catch (Throwable t) {
                    LlamaBindings.llama_sampler_free.invoke(sampler);
                    throw new IllegalArgumentException("The grammar does not accept its prefill: " + grammar.prefill(), t);
                }
            }
            return sampler;
        }
    }
    
    /** The prefill's tokens, as llama.cpp's common_sampling_init finds them */
    private int[] prefillTokens(String text) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment textSeg = arena.allocateFrom(text);
            int textLen = Math.toIntExact(textSeg.byteSize() - 1);
            int max = textLen + 16;
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_INT, max);
            int n = (int) LlamaBindings.llama_tokenize.invoke(vocabPtr, textSeg, textLen, buf, max, false, true);
            if (n < 0) throw new IllegalStateException("Tokenization failed with code: " + n);
            List<Integer> out = new ArrayList<>();
            MemorySegment piece = arena.allocate(256);
            for (int i = 0; i < n; i++) {
                int token = buf.getAtIndex(ValueLayout.JAVA_INT, i);
                if (i == 0 && !Character.isWhitespace(text.charAt(0))) {
                    // Some tokenizers add a space before the first special token
                    int len = (int) LlamaBindings.llama_token_to_piece.invoke(vocabPtr, token, piece, 256, 0, true);
                    if (len > 0 && Character.isWhitespace((char) piece.get(ValueLayout.JAVA_BYTE, 0))) continue;
                }
                out.add(token);
            }
            return out.stream().mapToInt(Integer::intValue).toArray();
        }
    }
    
    private Object createDrySampler(Dry dry) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            return LlamaBindings.llama_sampler_init_dry.invoke(vocabPtr, dry.multiplier(), dry.base(), dry.allowedLength(),
                    dry.lastN(), stringArray(arena, dry.sequenceBreakers()), (long) dry.sequenceBreakers().size());
        }
    }
    
    /**
     * Add the configured biases, and suppress the tokens that the model says must never be generated
     */
    private void addLogitBias(SamplerConfig config) throws Throwable {
        if (!config.logitBias.isEmpty()) requireVocab("A logit bias");
        if (vocabPtr == null) return;
        
        int vocabSize = vocabSize();
        for (Map.Entry<Integer, Float> entry : config.logitBias.entrySet()) {
            int token = entry.getKey();
            if (token < 0 || token >= vocabSize) throw new IllegalArgumentException("Invalid token ID: " + token);
            if (config.grammar != null && entry.getValue() == Float.NEGATIVE_INFINITY
                    && (boolean) LlamaBindings.llama_vocab_is_eog.invoke(vocabPtr, token)) {
                throw new IllegalArgumentException("A token that ends generation cannot be banned when a grammar is set: " + token);
            }
        }
        
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment count = arena.allocate(ValueLayout.JAVA_INT);
            MemorySegment suppressed = (MemorySegment) LlamaBindings.llama_vocab_get_suppress_tokens.invoke(vocabPtr, count);
            int nSuppressed = suppressed.equals(MemorySegment.NULL) ? 0 : count.get(ValueLayout.JAVA_INT, 0);
            int total = config.logitBias.size() + nSuppressed;
            if (total == 0) return;
            
            MemorySegment biases = arena.allocate(LlamaBindings.LOGIT_BIAS_LAYOUT, total);
            int i = 0;
            for (Map.Entry<Integer, Float> entry : config.logitBias.entrySet()) {
                setBias(biases, i++, entry.getKey(), entry.getValue());
            }
            MemorySegment tokens = suppressed.reinterpret((long) nSuppressed * Integer.BYTES);
            for (int k = 0; k < nSuppressed; k++) {
                setBias(biases, i++, tokens.getAtIndex(ValueLayout.JAVA_INT, k), Float.NEGATIVE_INFINITY);
            }
            add(LlamaBindings.llama_sampler_init_logit_bias.invoke(vocabSize, total, biases));
        }
    }
    
    private static void setBias(MemorySegment biases, int index, int token, float bias) {
        MemoryLayout layout = LlamaBindings.LOGIT_BIAS_LAYOUT;
        MemorySegment entry = biases.asSlice(index * layout.byteSize(), layout);
        entry.set(ValueLayout.JAVA_INT, 0, token);
        entry.set(ValueLayout.JAVA_FLOAT, Integer.BYTES, bias);
    }
    
    private static MemorySegment stringArray(Arena arena, List<String> strings) {
        MemorySegment array = arena.allocate(ValueLayout.ADDRESS, Math.max(1, strings.size()));
        for (int i = 0; i < strings.size(); i++) array.setAtIndex(ValueLayout.ADDRESS, i, arena.allocateFrom(strings.get(i)));
        return array;
    }
    
    private static String escapeRegex(String text) {
        return text.replaceAll("[.^$|()*+?\\[\\]{}\\\\]", "\\\\$0");
    }
    
    private void requireVocab(String user) {
        if (vocabPtr == null) throw new IllegalArgumentException(user + " needs the model's vocabulary");
    }
    
    private int vocabSize() throws Throwable {
        return (int) LlamaBindings.llama_vocab_n_tokens.invoke(vocabPtr);
    }
    
    /**
     * Tell the repetition penalties and DRY about tokens that were not sampled, such as the prompt.
     * {@link ffm.llama.session.GenerationSession} does this for each prefill.
     */
    public void acceptPrompt(int[] tokens) {
        ensureNotClosed();
        try {
            for (MemorySegment sampler : historySamplers) {
                for (int token : tokens) LlamaBindings.llama_sampler_accept.invoke(sampler, token);
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to pass the prompt to the sampler", t);
        }
    }
    
    /**
     * Forget the tokens so far and restart the grammar, for a new text. The random numbers continue.
     */
    public void resetHistory() {
        ensureNotClosed();
        try {
            if (grammarSampler != null) {
                LlamaBindings.llama_sampler_reset.invoke(grammarSampler);
                for (int token : grammarPrefill) LlamaBindings.llama_sampler_accept.invoke(grammarSampler, token);
            }
            for (MemorySegment sampler : historySamplers) LlamaBindings.llama_sampler_reset.invoke(sampler);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to reset the sampler", t);
        }
    }
    
    /**
     * Whether the configuration asks to sample on the GPU
     */
    public boolean isGpuSampling() {
        return gpuSampling;
    }
    
    /**
     * Called by {@link LlamaContext#setSampler}. llama.cpp ends the program if a sampler is set a second time.
     */
    public MemorySegment attachTo(LlamaContext context) {
        ensureNotClosed();
        if (attachedTo != null) throw new IllegalStateException("This sampler was already set on a context. Create a new one");
        attachedTo = context;
        return samplerChain;
    }
    
    /**
     * Sample a token from logits
     *
     * @param ctx Context containing the logits
     * @param idx Index of the token to sample (-1 for last)
     * @return Sampled token ID
     */
    public int sample(LlamaContext ctx, int idx) {
        ensureNotClosed();
        try {
            return (int) LlamaBindings.llama_sampler_sample.invoke(samplerChain, ctx.ptr(), idx);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to sample token", t);
        }
    }
    
    /**
     * Print sampler performance statistics
     */
    public void printPerformanceStats() {
        ensureNotClosed();
        try {
            LlamaBindings.llama_perf_sampler_print.invoke(samplerChain);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to print sampler stats", t);
        }
    }
    
    /**
     * Reset sampler performance counters
     */
    public void resetPerformanceStats() {
        ensureNotClosed();
        try {
            LlamaBindings.llama_perf_sampler_reset.invoke(samplerChain);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to reset sampler stats", t);
        }
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        
        try {
            if (attachedTo != null) attachedTo.removeSampler(this);
            LlamaBindings.llama_sampler_free.invoke(samplerChain);
        } catch (Throwable t) {
            System.err.println("Warning: Failed to free sampler: " + t.getMessage());
        }
    }
    
    /**
     * Checks if this sampler has been closed.
     *
     * @return true if close() has been called
     */
    public boolean isClosed() {
        return closed.get();
    }
    
    /**
     * Ensures this sampler is not closed.
     *
     * @throws IllegalStateException if sampler is closed
     */
    private void ensureNotClosed() {
        if (closed.get()) {
            throw new IllegalStateException("Sampler has been closed");
        }
    }
    
    /**
     * A GBNF grammar that the output has to follow
     *
     * @param triggerWords    The grammar starts at the first of these texts in the output, which must be part of what it matches
     * @param triggerTokens   The grammar starts at the first of these tokens, which must be part of what it matches.
     *                        Without any trigger, the grammar applies from the start
     * @param triggerPatterns The grammar starts where the first of these regular expressions matches, from the
     *                        expression's first group if it has one, else from the match
     * @param prefill         Text that the grammar reads before the output, for a grammar without triggers. A chat
     *                        template's grammar starts with the generation prompt, which is already in the prompt
     */
    public record LlamaGrammar(String gbnf, String rootRule, List<String> triggerWords, List<Integer> triggerTokens,
                               List<String> triggerPatterns, String prefill) {
        public LlamaGrammar {
            triggerWords = List.copyOf(triggerWords);
            triggerTokens = List.copyOf(triggerTokens);
            triggerPatterns = triggerPatterns == null ? List.of() : List.copyOf(triggerPatterns);
            if (prefill == null) prefill = "";
            // An empty text would be found everywhere
            if (triggerWords.contains("")) throw new IllegalArgumentException("A trigger word must not be empty");
            if (triggerPatterns.contains("")) throw new IllegalArgumentException("A trigger pattern must not be empty");
        }
        
        public LlamaGrammar(String gbnf, String rootRule, List<String> triggerWords, List<Integer> triggerTokens) {
            this(gbnf, rootRule, triggerWords, triggerTokens, List.of(), "");
        }
        
        public LlamaGrammar(String gbnf, String rootRule) {
            this(gbnf, rootRule, List.of(), List.of());
        }
        
        public static LlamaGrammar of(String gbnf) {
            return new LlamaGrammar(gbnf, "root");
        }
        
        /**
         * A grammar that allows only JSON that matches a JSON schema, see {@link JsonSchemaGrammar}
         *
         * @throws IllegalArgumentException if the schema is invalid or uses what a grammar cannot express
         */
        public static LlamaGrammar fromJsonSchema(String schema) {
            return of(JsonSchemaGrammar.convert(schema));
        }
        
        /**
         * A grammar that applies only once one of the words appears, such as {@code <tool_call>}
         */
        public static LlamaGrammar startingAt(String gbnf, String... triggerWords) {
            if (triggerWords.length == 0) throw new IllegalArgumentException("At least one trigger word is required");
            return new LlamaGrammar(gbnf, "root", List.of(triggerWords), List.of());
        }
        
        public boolean isLazy() {
            return !triggerWords.isEmpty() || !triggerTokens.isEmpty() || !triggerPatterns.isEmpty();
        }
    }
    
    /**
     * Penalties for tokens that already appeared
     *
     * @param lastN     Number of most recent tokens to look at
     * @param repeat    Divides the likelihood score of repeated tokens (1.0 = off)
     * @param frequency Subtracted once for each time the token appeared (0.0 = off)
     * @param presence  Subtracted once if the token appeared at all (0.0 = off)
     */
    public record Penalties(int lastN, float repeat, float frequency, float presence) {
        public Penalties {
            require(lastN >= 0, "lastN must not be negative");
            require(repeat > 0 && Float.isFinite(repeat) && Float.isFinite(1 / repeat), "repeat must be finite and greater than 0");
            require(Float.isFinite(frequency), "frequency must be finite");
            require(Float.isFinite(presence), "presence must be finite");
        }
        
        /** Penalize repeats among the last 64 tokens */
        public static Penalties repeat(float repeat) {
            return new Penalties(64, repeat, 0.0f, 0.0f);
        }
    }
    
    /**
     * DRY: penalizes tokens that would continue a sequence that already appeared
     *
     * @param multiplier       Strength of the penalty (0.0 = off)
     * @param base             The penalty grows by this factor with each repeated token, at least 1.0
     * @param allowedLength    Longest repeat that is not penalized
     * @param lastN            Number of most recent tokens to look at
     * @param sequenceBreakers Texts that end a repeated sequence. llama.cpp uses at most 64
     */
    public record Dry(float multiplier, float base, int allowedLength, int lastN, List<String> sequenceBreakers) {
        public Dry {
            require(Float.isFinite(multiplier) && multiplier >= 0, "multiplier must be finite and not negative");
            require(Float.isFinite(base) && base >= 1, "base must be finite and at least 1.0");
            require(allowedLength >= 0, "allowedLength must not be negative");
            require(lastN >= 0, "lastN must not be negative");
            sequenceBreakers = List.copyOf(sequenceBreakers);
        }
        
        /** The other settings as in llama.cpp's own programs */
        public static Dry of(float multiplier) {
            return new Dry(multiplier, 1.75f, 2, 64, List.of("\n", ":", "\"", "*"));
        }
    }
    
    /**
     * XTC: sometimes removes the most likely tokens, for more varied text
     *
     * @param probability Chance of removing tokens at each step
     * @param threshold   Of the tokens at least this likely, all but the least likely are removed. Above 0.5 it does nothing
     */
    public record Xtc(float probability, float threshold) {
        public Xtc {
            require(probability >= 0 && probability <= 1, "probability must be between 0.0 and 1.0");
            require(threshold >= 0 && threshold <= 1, "threshold must be between 0.0 and 1.0");
        }
    }
    
    /**
     * Varies the temperature between {@code temperature - range} and {@code temperature + range}:
     * lower when the model is sure of the next token, higher when it is not
     *
     * @param exponent How the model's uncertainty maps to the temperature (1.0 = evenly)
     */
    public record DynamicTemperature(float range, float exponent) {
        public DynamicTemperature {
            require(Float.isFinite(range) && range > 0, "range must be finite and greater than 0");
            require(Float.isFinite(exponent), "exponent must be finite");
        }
    }
    
    /**
     * Mirostat keeps the text at a chosen level of surprise. Of the other settings, only the temperature,
     * logit bias, grammar and seed apply with it.
     *
     * @param version 1 or 2
     * @param tau     Target surprise: lower is more focused
     * @param eta     How fast it adjusts
     */
    public record Mirostat(int version, float tau, float eta) {
        public Mirostat {
            require(version == 1 || version == 2, "version must be 1 or 2");
            require(Float.isFinite(tau) && tau >= 0, "tau must be finite and not negative");
            require(Float.isFinite(eta), "eta must be finite");
        }
        
        /** Mirostat 2 with llama.cpp's default settings */
        public static Mirostat v2() {
            return new Mirostat(2, 5.0f, 0.1f);
        }
    }
    
    /**
     * Adaptive-p: picks tokens whose probability is, over time, near a target. llama.cpp recommends only min-p beside it.
     *
     * @param target Probability to aim for, from 0.0 to 1.0
     * @param decay  How long earlier tokens count, from 0.0 to 0.99
     */
    public record AdaptiveP(float target, float decay) {
        public AdaptiveP {
            require(target >= 0 && target <= 1, "target must be between 0.0 and 1.0");
            require(decay >= 0 && decay <= 0.99f, "decay must be between 0.0 and 0.99");
        }
    }
    
    private static void require(boolean valid, String message) {
        if (!valid) throw new IllegalArgumentException(message);
    }
    
    /**
     * Configuration for sampling strategies
     */
    public static class SamplerConfig {
        public final float temperature;
        public final int topK;
        public final float topP;
        public final float minP;
        public final LlamaGrammar grammar;
        public final boolean greedy;
        public final int seed;
        /** Locally typical sampling (1.0 = off) */
        public final float typicalP;
        /** Keeps tokens within this many standard deviations of the best one (0.0 or less = off) */
        public final float topNSigma;
        /** For fill-in-the-middle prompts, after top-k and top-p */
        public final boolean infill;
        /** Added to the score of each token ID. Negative infinity bans the token */
        public final Map<Integer, Float> logitBias;
        /** Sample on the GPU as far as possible */
        public final boolean gpuSampling;
        // These are null when off
        public final Penalties penalties;
        public final Dry dry;
        public final Xtc xtc;
        public final DynamicTemperature dynamicTemperature;
        public final Mirostat mirostat;
        public final AdaptiveP adaptiveP;
        
        public SamplerConfig(float temperature, int topK, float topP, float minP, LlamaGrammar grammar, boolean greedy, int seed) {
            this(new Builder().temperature(temperature).topK(topK).topP(topP).minP(minP).grammar(grammar).greedy(greedy).seed(seed));
        }
        
        private SamplerConfig(Builder builder) {
            this.temperature = builder.temperature;
            this.topK = builder.topK;
            this.topP = builder.topP;
            this.minP = builder.minP;
            this.grammar = builder.grammar;
            this.greedy = builder.greedy;
            this.seed = builder.seed;
            this.typicalP = builder.typicalP;
            this.topNSigma = builder.topNSigma;
            this.infill = builder.infill;
            this.gpuSampling = builder.gpuSampling;
            this.logitBias = builder.logitBias;
            this.penalties = builder.penalties;
            this.dry = builder.dry;
            this.xtc = builder.xtc;
            this.dynamicTemperature = builder.dynamicTemperature;
            this.mirostat = builder.mirostat;
            this.adaptiveP = builder.adaptiveP;
            
            // Each of these picks the token, so only one can be used
            if ((greedy ? 1 : 0) + (mirostat != null ? 1 : 0) + (adaptiveP != null ? 1 : 0) > 1) {
                throw new IllegalArgumentException("Choose only one of greedy, Mirostat and adaptive-p");
            }
        }
        
        /**
         * Greedy sampling - always pick highest probability token
         * Best for deterministic, focused output
         */
        public static SamplerConfig greedy() {
            return new SamplerConfig(1.0f, 0, 1.0f, 0.0f, null, true, 0);
        }
        
        /**
         * Balanced sampling - good for general use
         * Temperature 0.7, top-p 0.9
         */
        public static SamplerConfig balanced() {
            return new SamplerConfig(0.7f, 40, 0.9f, 0.05f, null, false, (int) System.currentTimeMillis());
        }
        
        /**
         * Creative sampling - more diverse outputs
         * Temperature 0.9, top-p 0.95
         */
        public static SamplerConfig creative() {
            return new SamplerConfig(0.9f, 0, 0.95f, 0.05f, null, false, (int) System.currentTimeMillis());
        }
        
        /**
         * Precise sampling - focused but not deterministic
         * Temperature 0.3, top-k 10
         */
        public static SamplerConfig precise() {
            return new SamplerConfig(0.3f, 10, 0.9f, 0.0f, null, false, (int) System.currentTimeMillis());
        }
        
        /**
         * Custom configuration builder
         */
        public static Builder builder() {
            return new Builder();
        }
        
        @Override
        public String toString() {
            if (greedy) {
                return "SamplerConfig[greedy]";
            }
            return String.format("SamplerConfig[temp=%.2f, topK=%d, topP=%.2f, minP=%.2f]", temperature, topK, topP, minP);
        }
        
        /** A builder with these settings, to change some of them */
        public Builder toBuilder() {
            Builder b = new Builder();
            b.temperature = temperature;
            b.topK = topK;
            b.topP = topP;
            b.minP = minP;
            b.greedy = greedy;
            b.grammar = grammar;
            b.seed = seed;
            b.typicalP = typicalP;
            b.topNSigma = topNSigma;
            b.infill = infill;
            b.gpuSampling = gpuSampling;
            b.logitBias = logitBias;
            b.penalties = penalties;
            b.dry = dry;
            b.xtc = xtc;
            b.dynamicTemperature = dynamicTemperature;
            b.mirostat = mirostat;
            b.adaptiveP = adaptiveP;
            return b;
        }
        
        public static class Builder {
            private float temperature = 0.7f;
            private int topK = 40;
            private float topP = 0.9f;
            private float minP = 0.05f;
            private boolean greedy = false;
            private LlamaGrammar grammar = null;
            private int seed = (int) System.currentTimeMillis();
            private float typicalP = 1.0f;
            private float topNSigma = 0.0f;
            private boolean infill = false;
            private boolean gpuSampling = false;
            private Map<Integer, Float> logitBias = Map.of();
            private Penalties penalties = null;
            private Dry dry = null;
            private Xtc xtc = null;
            private DynamicTemperature dynamicTemperature = null;
            private Mirostat mirostat = null;
            private AdaptiveP adaptiveP = null;
            
            public Builder temperature(float temperature) {
                this.temperature = temperature;
                return this;
            }
            
            public Builder topK(int topK) {
                this.topK = topK;
                return this;
            }
            
            public Builder topP(float topP) {
                this.topP = topP;
                return this;
            }
            
            public Builder minP(float minP) {
                this.minP = minP;
                return this;
            }
            
            public Builder grammar(LlamaGrammar grammar) {
                this.grammar = grammar;
                return this;
            }
            
            public Builder greedy(boolean greedy) {
                this.greedy = greedy;
                return this;
            }
            
            public Builder seed(int seed) {
                this.seed = seed;
                return this;
            }
            
            public Builder typicalP(float typicalP) {
                this.typicalP = typicalP;
                return this;
            }
            
            public Builder topNSigma(float topNSigma) {
                this.topNSigma = topNSigma;
                return this;
            }
            
            /**
             * Sample on the GPU as far as possible, which saves copying the scores of the whole vocabulary for each
             * token. These run there: logit bias, repetition penalties, temperature, top-k, top-p, min-p, dynamic
             * temperature, greedy and random. From the first one that does not, the rest run on the CPU, so this does
             * nothing with a grammar. The same seed can give other text than on the CPU. Experimental in llama.cpp.
             */
            public Builder gpuSampling(boolean gpuSampling) {
                this.gpuSampling = gpuSampling;
                return this;
            }
            
            public Builder infill(boolean infill) {
                this.infill = infill;
                return this;
            }
            
            public Builder logitBias(Map<Integer, Float> logitBias) {
                this.logitBias = Map.copyOf(logitBias);
                return this;
            }
            
            public Builder penalties(Penalties penalties) {
                this.penalties = penalties;
                return this;
            }
            
            public Builder dry(Dry dry) {
                this.dry = dry;
                return this;
            }
            
            public Builder xtc(Xtc xtc) {
                this.xtc = xtc;
                return this;
            }
            
            public Builder dynamicTemperature(DynamicTemperature dynamicTemperature) {
                this.dynamicTemperature = dynamicTemperature;
                return this;
            }
            
            public Builder mirostat(Mirostat mirostat) {
                this.mirostat = mirostat;
                return this;
            }
            
            public Builder adaptiveP(AdaptiveP adaptiveP) {
                this.adaptiveP = adaptiveP;
                return this;
            }
            
            public SamplerConfig build() {
                return new SamplerConfig(this);
            }
        }
    }
}