package ffm.llama.speculative;

/**
 * Guesses the tokens that come next, so that {@link ffm.llama.session.GenerationSession} can check several at once
 * with the model. Good guesses make generation faster, and wrong ones only cost a little time: the text is the same
 * as without guessing, apart from rounding differences of batched computation.
 */
public interface Drafter extends AutoCloseable {
    
    /**
     * Guess the next tokens
     *
     * @param history   All tokens so far, the last of which the model has not read yet
     * @param maxTokens The most tokens to guess
     * @return The guessed tokens, at most {@code maxTokens}, and empty for no guess
     */
    int[] draft(int[] history, int maxTokens);
    
    /**
     * Tell the drafter how many of its last guesses were right, for its statistics
     */
    default void accepted(int drafted, int accepted) {}
    
    @Override
    default void close() {}
}
