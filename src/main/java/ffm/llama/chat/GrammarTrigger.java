package ffm.llama.chat;

/**
 * Where a lazy grammar starts to apply, as llama.cpp's {@code common_grammar_trigger}.
 *
 * @param type  what the value is
 * @param value a word or a regular expression, or a token's text
 * @param token the token, for {@link Type#TOKEN}, or -1
 */
public record GrammarTrigger(Type type, String value, int token) {
    
    public enum Type {
        /** A token */
        TOKEN,
        /** A word */
        WORD,
        /** A regular expression that may match anywhere */
        PATTERN,
        /** A regular expression that must match the whole output */
        PATTERN_FULL
    }
    
    public GrammarTrigger {
        if (type == null) throw new IllegalArgumentException("type must not be null");
        if (value == null) value = "";
    }
    
    public static GrammarTrigger word(String word) {
        return new GrammarTrigger(Type.WORD, word, -1);
    }
    
    public static GrammarTrigger pattern(String pattern) {
        return new GrammarTrigger(Type.PATTERN, pattern, -1);
    }
}
