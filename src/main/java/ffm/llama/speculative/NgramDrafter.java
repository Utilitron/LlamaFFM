package ffm.llama.speculative;

/**
 * Guesses by looking for the last tokens earlier in the text, and proposing what followed them there. It needs no
 * second model, and helps most when the output repeats parts of the prompt, as when editing code or quoting a
 * document. Like llama.cpp's {@code ngram-simple}.
 */
public final class NgramDrafter implements Drafter {
    
    private final int ngramSize;
    private final int minTokens;
    
    /**
     * @param ngramSize How many of the last tokens must match, such as 3
     * @param minTokens The fewest tokens worth guessing. Shorter guesses are dropped
     */
    public NgramDrafter(int ngramSize, int minTokens) {
        if (ngramSize < 1) throw new IllegalArgumentException("ngramSize must be at least 1");
        if (minTokens < 1) throw new IllegalArgumentException("minTokens must be at least 1");
        this.ngramSize = ngramSize;
        this.minTokens = minTokens;
    }
    
    public NgramDrafter() {
        this(3, 2);
    }
    
    @Override
    public int[] draft(int[] history, int maxTokens) {
        int length = history.length;
        if (maxTokens < minTokens || length <= ngramSize) return new int[0];
        int tail = length - ngramSize;
        // The most recent earlier match is usually the best one
        for (int start = tail - 1; start >= 0; start--) {
            int i = 0;
            while (i < ngramSize && history[start + i] == history[tail + i]) i++;
            if (i < ngramSize) continue;
            int from = start + ngramSize;
            int count = Math.min(maxTokens, length - from);
            if (count < minTokens) continue;
            int[] draft = new int[count];
            System.arraycopy(history, from, draft, 0, count);
            return draft;
        }
        return new int[0];
    }
}
