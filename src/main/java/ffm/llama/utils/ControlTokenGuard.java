package ffm.llama.utils;

import java.util.Collection;
import java.util.List;
import java.util.TreeSet;

/**
 * Keeps control tokens written in a message, such as [INST] or &lt;|im_end|&gt;, from being read as real ones.
 * Every occurrence is marked with a split point. Tokenizing the parts between the split points
 * separately turns it into plain text, while the control tokens of the chat template stay real.
 */
public class ControlTokenGuard {
    
    /** Not a character, so it does not occur in text */
    private static final char SPLIT = '\uFFFF';
    
    private final List<String> controlTokens;
    
    /**
     * @param controlTokens The text of the model's control tokens
     */
    public ControlTokenGuard(Collection<String> controlTokens) {
        // A single character cannot be split
        this.controlTokens = controlTokens.stream().filter(token -> token.codePointCount(0, token.length()) > 1).toList();
    }
    
    /**
     * Mark the control tokens in a message
     */
    public String protect(String content) {
        String text = content.replace(String.valueOf(SPLIT), "");
        
        TreeSet<Integer> splits = new TreeSet<>();
        for (String token : controlTokens) {
            int afterFirst = Character.charCount(token.codePointAt(0));
            for (int at = text.indexOf(token); at != -1; at = text.indexOf(token, at + 1)) {
                splits.add(at + afterFirst);
            }
        }
        
        StringBuilder marked = new StringBuilder(text);
        for (int split : splits.descendingSet()) marked.insert(split, SPLIT);
        return marked.toString();
    }
    
    /**
     * Split a prompt into the parts to tokenize separately
     */
    public static String[] split(String prompt) {
        return prompt.split(String.valueOf(SPLIT), -1);
    }
}
