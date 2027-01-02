package ffm.llama.session;

import ffm.llama.cache.KvCacheManager;
import ffm.llama.context.LlamaContext;
import ffm.llama.context.state.SequenceStateOption;
import ffm.llama.model.ModelArchitecture;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Remembers which text a context holds, so that the next prompt only has to read what is new. Give the same cache to
 * each {@link GenerationSession} of one context, and use {@link GenerationSession#replacePrompt}.
 * <p>
 * Most models can go back to any point of their text. Recurrent and hybrid models, such as Mamba and Qwen 3.5, cannot,
 * and models with a sliding window, such as Gemma 3, only for a short way. For them the cache keeps a few checkpoints
 * in RAM, and goes back to the last one that fits.
 * <p>
 * Not thread-safe, like the context. Change the context only through sessions that use this cache.
 */
public final class PromptCache {
    
    /** The first one, which may hold a system prompt that many conversations share, and the newest ones */
    private static final int MAX_CHECKPOINTS = 4;
    
    private final LlamaContext context;
    private int[] tokens = new int[16];
    private int count;
    /** Tokens from here on were moved by a context shift, or came after that, so a new text would not give the same state */
    private int exactCount = Integer.MAX_VALUE;
    private int promptCount;
    /** The context holds text that is not in {@code tokens} */
    private boolean unknown;
    private final List<Checkpoint> checkpoints = new ArrayList<>();
    private ModelArchitecture architecture;
    
    /** @param position the number of tokens that the state has read */
    private record Checkpoint(int position, byte[] state) {}
    
    /** Where to go back to, with the checkpoint for it, or null if the context can go back by itself */
    private record Target(int position, Checkpoint checkpoint) {}
    
    public PromptCache(LlamaContext context) {
        this.context = context;
    }
    
    LlamaContext context() {
        return context;
    }
    
    /** The number of tokens in the last whole prompt, without the answer */
    public int getPromptTokens() {
        return promptCount;
    }
    
    /** How many of the prompt's first tokens would not have to be read again */
    public int countReusable(int[] prompt) {
        return target(prompt).position();
    }
    
    private Target target(int[] prompt) {
        int common = commonPrefix(prompt);
        KvCacheManager kv = context.kvCache();
        if (common == 0 || kv.getMaxSequencePosition(0) + 1 != count) return new Target(0, null);
        if (common == count || canGoBackTo(common, kv)) return new Target(common, null);
        for (Checkpoint checkpoint : checkpoints.reversed()) {
            if (checkpoint.position() <= common) return new Target(checkpoint.position(), checkpoint);
        }
        return new Target(0, null);
    }
    
    /** The last token of a prompt is always read again, because only that gives the scores for the next one */
    int commonPrefix(int[] prompt) {
        if (unknown) return 0;
        int limit = Math.min(Math.min(count, exactCount), prompt.length - 1);
        int common = 0;
        while (common < limit && tokens[common] == prompt[common]) common++;
        return common;
    }
    
    private boolean canGoBackTo(int position, KvCacheManager kv) {
        if (isRecurrent()) return false;
        int window = slidingWindow();
        if (window == 0) return true;
        // The next token looks at the window - 1 tokens before it, as in llama.cpp's server
        int first = kv.getMinSequencePosition(0);
        return first == 0 || first < position - window + 2;
    }
    
    private boolean isRecurrent() {
        return architecture().recurrent() || architecture().hybrid();
    }
    
    private int slidingWindow() {
        return context.getModelConfig().isFullSlidingWindowCache() ? 0 : Math.max(0, architecture().slidingWindow());
    }
    
    private ModelArchitecture architecture() {
        if (architecture == null) architecture = context.getModel().getArchitecture();
        return architecture;
    }
    
    /** Whether going back needs checkpoints */
    boolean needsCheckpoints() {
        return isRecurrent() || slidingWindow() > 0;
    }
    
    /**
     * Take everything out of the context that is not the start of this prompt
     *
     * @return the number of tokens that stay
     */
    int rewind(int[] prompt) {
        Target target = target(prompt);
        int position = target.position();
        if (position > 0 && position < count) {
            try {
                if (target.checkpoint() != null) {
                    context.contextStateIO().loadSequence(target.checkpoint().state(), 0, SequenceStateOption.PARTIAL_ONLY);
                }
                if (!context.kvCache().removeKvCacheTokens(0, position, -1)) position = 0;
            } catch (RuntimeException e) {
                // Reading the whole prompt again always works
                position = 0;
            }
        }
        if (position == 0) {
            clear();
            return 0;
        }
        count = position;
        exactCount = Integer.MAX_VALUE;
        int kept = position;
        checkpoints.removeIf(checkpoint -> checkpoint.position() > kept);
        return position;
    }
    
    /** Remember the state after the tokens so far */
    void checkpoint() {
        if (count == 0 || checkpoints.stream().anyMatch(checkpoint -> checkpoint.position() == count)) return;
        byte[] state;
        try {
            state = context.contextStateIO().saveSequence(0, SequenceStateOption.PARTIAL_ONLY);
        } catch (RuntimeException e) {
            // Only costs time later
            return;
        }
        if (checkpoints.size() == MAX_CHECKPOINTS) checkpoints.remove(1);
        checkpoints.add(new Checkpoint(count, state));
    }
    
    void promptRead() {
        promptCount = count;
    }
    
    /** Empty the context */
    void clear() {
        context.kvCache().clearKvCache();
        forget();
        unknown = false;
    }
    
    /** The context's text was changed in a way that is not known, so the next prompt must start anew */
    void invalidate() {
        forget();
        unknown = true;
    }
    
    private void forget() {
        count = 0;
        promptCount = 0;
        exactCount = Integer.MAX_VALUE;
        checkpoints.clear();
    }
    
    void append(int token) {
        if (count == tokens.length) tokens = Arrays.copyOf(tokens, tokens.length * 2);
        tokens[count++] = token;
    }
    
    /** The tokens from {@code start} on were discarded, and the later ones moved back */
    void discard(int start, int discarded) {
        int end = Math.min(start + discarded, count);
        if (start < end) {
            System.arraycopy(tokens, end, tokens, start, count - end);
            count -= end - start;
        }
        exactCount = Math.min(exactCount, start);
        promptCount = Math.min(promptCount, start);
        checkpoints.removeIf(checkpoint -> checkpoint.position() > start);
    }
    
    int count() {
        return count;
    }
    
    int token(int index) {
        return tokens[index];
    }
    
    int[] tokens(int from) {
        return Arrays.copyOfRange(tokens, from, count);
    }
}
