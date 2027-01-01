package ffm.llama.chat;

import java.util.Objects;

/**
 * A call of a tool that the model made.
 *
 * @param id the call's ID, or null
 * @param name the tool's name
 * @param arguments the arguments, as JSON text
 */
public record ToolCall(String id, String name, String arguments) {
    
    public ToolCall {
        Objects.requireNonNull(name, "name");
        if (arguments == null) arguments = "{}";
    }
}
