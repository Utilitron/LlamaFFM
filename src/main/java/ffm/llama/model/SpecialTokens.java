package ffm.llama.model;

/**
 * IDs of a model's special tokens. A token the model does not have is -1.
 *
 * @param addBos    Whether the tokenizer puts {@code bos} before a text
 * @param addEos    Whether the tokenizer puts {@code eos} after a text
 * @param addSep    Whether the tokenizer puts {@code separator} between two texts
 * @param fimPrefix Marks the text before the gap, for fill-in-the-middle
 * @param fimSuffix Marks the text after the gap
 * @param fimMiddle Marks where the model fills the gap
 */
public record SpecialTokens(
        int bos,
        int eos,
        int eot,
        int separator,
        int newline,
        int padding,
        int mask,
        boolean addBos,
        boolean addEos,
        boolean addSep,
        int fimPrefix,
        int fimSuffix,
        int fimMiddle,
        int fimPadding,
        int fimRepository,
        int fimSeparator
) {
    /**
     * Whether the model has the tokens for fill-in-the-middle prompts
     */
    public boolean supportsInfill() {
        return fimPrefix >= 0 && fimSuffix >= 0 && fimMiddle >= 0;
    }
}
