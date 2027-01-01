package ffm.llama.session;

/**
 * Outcome of a generation.
 *
 * @param promptTokens    Number of tokens in the prompt
 * @param generatedTokens Number of tokens generated
 * @param finishReason    Why generation ended
 */
public record GenerationResult(int promptTokens, int generatedTokens, FinishReason finishReason) {
    
    public enum FinishReason {
        /** The model ended its reply */
        END_OF_GENERATION,
        /** The token limit was reached */
        MAX_TOKENS,
        /** The context is full, and the model cannot discard old tokens */
        CONTEXT_FULL,
        /** The callback asked to stop, or the abort check of the context did */
        CALLBACK
    }
}
