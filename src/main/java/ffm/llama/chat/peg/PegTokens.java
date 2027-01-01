package ffm.llama.chat.peg;

import ffm.llama.model.LlamaModel;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * A model's special tokens, the control tokens and the ones its makers added, by their text. A parser can then match
 * such a token only where the model wrote the token itself, not the same text. A port of llama.cpp's
 * {@code common_peg_tokens}.
 */
public final class PegTokens {
    
    /** No tokens: parsers match text only */
    public static final PegTokens NONE = new PegTokens(Map.of());
    
    private static final int ATTR_CONTROL = 8;
    private static final int ATTR_USER_DEFINED = 16;
    
    private final Map<String, Integer> ids;
    
    private PegTokens(Map<String, Integer> ids) {
        this.ids = Collections.unmodifiableMap(ids);
    }
    
    /** Tokens with these texts and ids */
    public static PegTokens of(Map<String, Integer> ids) {
        return new PegTokens(new HashMap<>(ids));
    }
    
    /** The model's control tokens and the tokens its makers added */
    public static PegTokens of(LlamaModel model) {
        Map<String, Integer> ids = new HashMap<>();
        int size = model.getVocabSize();
        for (int id = 0; id < size; id++) {
            int attributes = model.getTokenAttributes(id);
            if ((attributes & (ATTR_CONTROL | ATTR_USER_DEFINED)) != 0) ids.putIfAbsent(model.getTokenText(id), id);
        }
        return new PegTokens(ids);
    }
    
    /** The token with the text, or -1 if no special token has it */
    public int id(String text) {
        return ids.getOrDefault(text, -1);
    }
    
    public Map<String, Integer> ids() {
        return ids;
    }
}
