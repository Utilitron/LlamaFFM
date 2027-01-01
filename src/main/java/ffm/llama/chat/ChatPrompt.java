package ffm.llama.chat;

import ffm.llama.jinja.Template;
import ffm.llama.model.LlamaModel;

import java.util.ArrayList;
import java.util.List;

/**
 * A rendered chat prompt. It knows which text came from the messages, so that a special token a user typed
 * stays plain text when the prompt is tokenized.
 *
 * @param parts the prompt's text, in pieces
 * @param generationPrompt the text that starts the model's answer, which the template adds at the end
 */
public record ChatPrompt(List<Template.Part> parts, String generationPrompt) {
    
    public ChatPrompt {
        parts = List.copyOf(parts);
    }
    
    /** The whole prompt */
    public String text() {
        StringBuilder out = new StringBuilder();
        for (Template.Part part : parts) out.append(part.text());
        return out.toString();
    }
    
    /**
     * Tokenize the prompt. The template's own text may hold special tokens, and the messages' text is tokenized as plain text.
     * The model's start token is not added: the template writes it when the model needs it.
     */
    public int[] tokenize(LlamaModel model) {
        List<int[]> pieces = new ArrayList<>();
        int size = 0;
        for (Template.Part part : parts) {
            int[] tokens = model.tokenize(part.text(), false, !part.fromInput() || part.media());
            pieces.add(tokens);
            size += tokens.length;
        }
        int[] out = new int[size];
        int at = 0;
        for (int[] piece : pieces) {
            System.arraycopy(piece, 0, out, at, piece.length);
            at += piece.length;
        }
        return out;
    }
    
    @Override
    public String toString() {
        return text();
    }
}
