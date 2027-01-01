package ffm.llama.chat;

import java.util.List;
import java.util.Objects;

/**
 * A message of a conversation, in the shape that chat templates read.
 *
 * @param role {@code system}, {@code user}, {@code assistant}, {@code tool}, or another role the template knows
 * @param content the text, or empty when the content is in parts
 * @param contentParts the content as pieces, or empty
 * @param reasoningContent what the model thought before it answered, or empty
 * @param toolCalls the tools the model called in this message
 * @param toolName for a tool's result, the tool's name, or empty
 * @param toolCallId for a tool's result, the call's ID, or empty
 */
public record Message(String role, String content, List<ContentPart> contentParts, String reasoningContent, List<ToolCall> toolCalls,
                      String toolName, String toolCallId) {
    
    public Message {
        Objects.requireNonNull(role, "role");
        if (content == null) content = "";
        contentParts = contentParts == null ? List.of() : List.copyOf(contentParts);
        if (reasoningContent == null) reasoningContent = "";
        toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
        if (toolName == null) toolName = "";
        if (toolCallId == null) toolCallId = "";
        if (!content.isEmpty() && !contentParts.isEmpty()) throw new IllegalArgumentException("Cannot specify both content and content_parts");
    }
    
    public static Message system(String content) {
        return new Message("system", content, null, null, null, null, null);
    }
    
    public static Message user(String content) {
        return new Message("user", content, null, null, null, null, null);
    }
    
    /** A user message with text and media markers */
    public static Message user(List<ContentPart> parts) {
        return new Message("user", null, parts, null, null, null, null);
    }
    
    public static Message assistant(String content) {
        return new Message("assistant", content, null, null, null, null, null);
    }
    
    /** An answer of the model, with what it thought before */
    public static Message assistant(String content, String reasoningContent) {
        return new Message("assistant", content, null, reasoningContent, null, null, null);
    }
    
    /** An answer of the model that calls tools */
    public static Message assistant(String content, List<ToolCall> toolCalls) {
        return new Message("assistant", content, null, null, toolCalls, null, null);
    }
    
    /** A tool's result */
    public static Message tool(String toolCallId, String toolName, String content) {
        return new Message("tool", content, null, null, null, toolName, toolCallId);
    }
    
    boolean containsMedia() {
        return contentParts.stream().anyMatch(ContentPart::isMedia);
    }
    
    /** The text of the content, with its text parts joined by a delimiter */
    public String renderContent(String delimiter) {
        if (!content.isEmpty()) return content;
        StringBuilder text = new StringBuilder();
        for (ContentPart part : contentParts) {
            if (part.type().equals("text")) {
                if (!text.isEmpty()) text.append(delimiter);
                text.append(part.text());
            }
        }
        return text.toString();
    }
}
