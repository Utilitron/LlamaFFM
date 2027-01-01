package ffm.llama.speculative;

import ffm.llama.batch.LlamaBatch;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/**
 * Guesses with a much smaller model that has the same vocabulary, such as Qwen2.5 0.5B for Qwen2.5 7B. It keeps its
 * own context, which reads the same text as the main one. Like llama.cpp's {@code draft}.
 */
public final class DraftModelDrafter implements Drafter {
    
    /** llama.cpp allows this many more or fewer tokens in the draft model's vocabulary */
    private static final int MAX_VOCAB_DIFFERENCE = 128;
    
    private final LlamaModel draft;
    private final LlamaContext context;
    private final float minProbability;
    private final int batchSize;
    private final int vocabSize;
    /** The tokens in the draft context */
    private int[] done = new int[0];
    private long drafted;
    private long accepted;
    
    /**
     * @param draft          The draft model, which stays open after this drafter closes
     * @param target         The main model, whose vocabulary the draft model must share
     * @param contextConfig  Settings of the draft context, whose contextSize must be at least the main one
     * @param minProbability Stop guessing once the draft model is less sure than this of a token, such as 0.75
     * @throws IllegalArgumentException if the vocabularies differ
     */
    public DraftModelDrafter(LlamaModel draft, LlamaModel target, ModelConfig contextConfig, float minProbability) {
        if (!(minProbability >= 0 && minProbability < 1)) throw new IllegalArgumentException("minProbability must be from 0 to below 1");
        requireSameVocabulary(draft, target);
        this.draft = draft;
        this.minProbability = minProbability;
        this.context = new LlamaContext(draft, contextConfig);
        this.batchSize = contextConfig.getBatchSize();
        this.vocabSize = draft.getVocabSize();
    }
    
    /** A draft context of the main model's context size */
    public DraftModelDrafter(LlamaModel draft, LlamaModel target, int contextSize) {
        this(draft, target, ModelConfig.Builder.create().contextSize(contextSize).build(), 0.75f);
    }
    
    /** As llama.cpp's common_speculative_are_compatible */
    static void requireSameVocabulary(LlamaModel draft, LlamaModel target) {
        if (Math.abs(draft.getVocabSize() - target.getVocabSize()) > MAX_VOCAB_DIFFERENCE) {
            throw new IllegalArgumentException("The draft model has a different vocabulary: " + draft.getVocabSize()
                    + " tokens, the main model " + target.getVocabSize());
        }
        if (draft.getBosToken() != target.getBosToken() || draft.getEosToken() != target.getEosToken()) {
            throw new IllegalArgumentException("The draft model has other start or end tokens than the main model");
        }
        int common = Math.min(draft.getVocabSize(), target.getVocabSize());
        for (int token = 0; token < common; token += Math.max(1, common / 512)) {
            if (!Arrays.equals(draft.tokenToBytes(token), target.tokenToBytes(token))) {
                throw new IllegalArgumentException("The draft model has a different vocabulary: token " + token + " differs");
            }
        }
    }
    
    @Override
    public int[] draft(int[] history, int maxTokens) {
        if (maxTokens <= 0 || history.length == 0) return new int[0];
        int contextSize = context.getModelConfig().getContextSize();
        // Leave room for the guesses
        if (history.length + maxTokens > contextSize) maxTokens = contextSize - history.length;
        if (maxTokens <= 0) return new int[0];
        
        int common = 0;
        while (common < done.length && common < history.length && done[common] == history[common]) common++;
        // The last token must be read to have logits
        if (common == history.length) common--;
        if (common < done.length && !context.kvCache().removeKvCacheTokens(0, common, -1)) {
            // A recurrent model cannot drop single tokens
            context.kvCache().clearKvCache();
            common = 0;
        }
        
        for (int start = common; start < history.length; start += batchSize) {
            int count = Math.min(batchSize, history.length - start);
            try (LlamaBatch batch = LlamaBatch.create(count)) {
                for (int i = 0; i < count; i++) batch.add(history[start + i], start + i, 0, start + i == history.length - 1);
                decode(batch);
            }
        }
        
        int[] guesses = new int[maxTokens];
        int count = 0;
        int read = 0;
        while (count < maxTokens) {
            int token = bestToken();
            if (token < 0) break;
            guesses[count++] = token;
            if (count == maxTokens || draft.isEndOfGeneration(token)) break;
            try (LlamaBatch batch = LlamaBatch.create(1)) {
                batch.add(token, history.length + read, 0, true);
                decode(batch);
            }
            read++;
        }
        done = Arrays.copyOf(history, history.length + read);
        System.arraycopy(guesses, 0, done, history.length, read);
        return Arrays.copyOf(guesses, count);
    }
    
    private void decode(LlamaBatch batch) {
        int result = context.decoder().decode(batch);
        if (result != 0) throw new IllegalStateException("The draft model failed to decode, code " + result);
    }
    
    /** The most likely token, or -1 if it is less likely than minProbability */
    private int bestToken() {
        MemorySegment logits = context.decoder().getLogitsIth(-1).reinterpret((long) vocabSize * Float.BYTES);
        int best = 0;
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < vocabSize; i++) {
            float value = logits.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            if (value > max) {
                max = value;
                best = i;
            }
        }
        if (minProbability > 0) {
            double sum = 0;
            for (int i = 0; i < vocabSize; i++) sum += Math.exp(logits.getAtIndex(ValueLayout.JAVA_FLOAT, i) - max);
            if (1 / sum < minProbability) return -1;
        }
        return best;
    }
    
    @Override
    public void accepted(int drafted, int accepted) {
        this.drafted += drafted;
        this.accepted += accepted;
    }
    
    /** Share of the guesses that were right, or NaN before any guess */
    public double getAcceptanceRate() {
        return drafted == 0 ? Double.NaN : (double) accepted / drafted;
    }
    
    @Override
    public void close() {
        context.close();
    }
}
