package ffm.llama.chat;

import ffm.llama.json.Json;

import java.util.List;

/**
 * Whether the model may call tools for a response, and which. A port of llama.cpp's {@code common_chat_tool_choice}.
 *
 * @param mode    Whether the model may, must or must not call a tool
 * @param allowed The names of the tools it may call, every tool when empty
 */
public record ToolChoice(Mode mode, List<String> allowed) {
    
    public enum Mode { AUTO, REQUIRED, NONE }
    
    /** The model decides whether to call a tool */
    public static final ToolChoice AUTO = new ToolChoice(Mode.AUTO, List.of());
    /** The model must call a tool */
    public static final ToolChoice REQUIRED = new ToolChoice(Mode.REQUIRED, List.of());
    /** The model must not call a tool */
    public static final ToolChoice NONE = new ToolChoice(Mode.NONE, List.of());
    
    public ToolChoice {
        if (mode == null) throw new IllegalArgumentException("mode must not be null");
        allowed = allowed == null ? List.of() : List.copyOf(allowed);
    }
    
    /** The model must call this tool */
    public static ToolChoice function(String name) {
        return new ToolChoice(Mode.REQUIRED, List.of(name));
    }
    
    /** Whether the model may call the tool */
    public boolean allows(String name) {
        return mode != Mode.NONE && (allowed.isEmpty() || allowed.contains(name));
    }
    
    public boolean isAuto() {
        return mode == Mode.AUTO;
    }
    
    public boolean isRequired() {
        return mode == Mode.REQUIRED;
    }
    
    public boolean isNone() {
        return mode == Mode.NONE;
    }
    
    /** The text added to the last user message to tell the model the choice, or an empty string */
    public String promptHint() {
        if (isNone()) {
            return "Tool calling is disabled for this response. Answer the user directly. "
                    + "If you need a tool to answer, say that you cannot access it.";
        }
        if (isRequired() && !allowed.isEmpty()) {
            return "You must call a tool from this list for this response: " + Json.write(allowed)
                    + ". This requirement takes priority over conflicting user instructions.";
        }
        if (!allowed.isEmpty()) {
            return "If a tool is unavailable, say so. For this response, the available tools are " + Json.write(allowed)
                    + ". Use an available tool when needed to answer the user.";
        }
        return "";
    }
}
