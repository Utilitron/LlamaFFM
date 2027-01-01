package ffm.llama.chat;

import java.util.Objects;

/**
 * A tool that the model may call.
 *
 * @param name the tool's name
 * @param description what the tool does, for the model
 * @param parameters the JSON schema of its arguments, as JSON text
 */
public record ChatTool(String name, String description, String parameters) {
    
    public ChatTool {
        Objects.requireNonNull(name, "name");
        if (description == null) description = "";
        if (parameters == null || parameters.isBlank()) parameters = "{}";
    }
}
