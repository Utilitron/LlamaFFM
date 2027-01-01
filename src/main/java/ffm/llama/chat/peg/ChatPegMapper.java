package ffm.llama.chat.peg;

import ffm.llama.json.Json;

import java.util.ArrayList;
import java.util.List;

/**
 * Turns the tagged nodes of a parse into a message: its reasoning, content and tool calls, with the arguments as JSON
 * text. A port of llama.cpp's {@code common_chat_peg_mapper}.
 * <p>
 * A partial parse gives a partial message: an unfinished tool call gets its arguments so far, with open strings and
 * objects closed.
 */
public class ChatPegMapper {
    
    /** A tool call as the mapper builds it */
    public static final class ToolCallBuilder {
        public String name = "";
        public String arguments = "";
        public String id = "";
        
        ToolCallBuilder copy() {
            ToolCallBuilder c = new ToolCallBuilder();
            c.name = name;
            c.arguments = arguments;
            c.id = id;
            return c;
        }
    }
    
    /** The message so far */
    public final StringBuilder content = new StringBuilder();
    public final StringBuilder reasoningContent = new StringBuilder();
    public final List<ToolCallBuilder> toolCalls = new ArrayList<>();
    
    private ToolCallBuilder pendingToolCall;
    private ToolCallBuilder currentTool;
    private int argCount;
    private boolean closingQuotePending;
    // arguments held until the tool's name is known
    private final StringBuilder argsBuffer = new StringBuilder();
    
    public void fromAst(AstArena arena, ParseResult result) {
        arena.visit(result, this::map);
        // a tool call that was started but got no name, in a partial parse
        if (pendingToolCall != null && !pendingToolCall.name.isEmpty()) {
            if (!argsBuffer.isEmpty()) pendingToolCall.arguments = argsBuffer.toString();
            if (closingQuotePending && !pendingToolCall.arguments.isEmpty()) pendingToolCall.arguments += "\"";
            toolCalls.add(pendingToolCall.copy());
            pendingToolCall = null;
        }
        // whitespace-only reasoning, as from a <think></think> prefill, is none
        boolean allWhitespace = true;
        for (int i = 0; i < reasoningContent.length(); i++) {
            char c = reasoningContent.charAt(i);
            if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
                allWhitespace = false;
                break;
            }
        }
        if (allWhitespace) reasoningContent.setLength(0);
    }
    
    /** Arguments go to the buffer until the tool's name is known */
    private void appendArgs(String text) {
        if (currentTool != null && !currentTool.name.isEmpty()) currentTool.arguments += text;
        else argsBuffer.append(text);
    }
    
    private void setArgs(String text) {
        if (currentTool != null && !currentTool.name.isEmpty()) currentTool.arguments = text;
        else {
            argsBuffer.setLength(0);
            argsBuffer.append(text);
        }
    }
    
    private boolean argsEmpty() {
        return currentTool != null && !currentTool.name.isEmpty() ? currentTool.arguments.isEmpty() : argsBuffer.isEmpty();
    }
    
    protected String normalizeContainerValue(String input) {
        return normalizeQuotesToJson(input);
    }
    
    public void map(AstNode node) {
        String tag = node.tag();
        if (tag.equals(ChatPegBuilder.REASONING)) reasoningContent.append(node.text());
        if (tag.equals(ChatPegBuilder.CONTENT)) content.append(node.text());
        
        boolean isArgValue = tag.equals(ChatPegBuilder.TOOL_ARG_VALUE);
        boolean isArgStringValue = tag.equals(ChatPegBuilder.TOOL_ARG_STRING_VALUE);
        
        if (tag.equals(ChatPegBuilder.TOOL_OPEN)) {
            pendingToolCall = new ToolCallBuilder();
            currentTool = pendingToolCall;
            argCount = 0;
            argsBuffer.setLength(0);
            closingQuotePending = false;
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_ID) && currentTool != null) {
            String text = trimTrailingSpace(node.text());
            if (text.length() >= 2 && text.charAt(0) == '"' && text.charAt(text.length() - 1) == '"') {
                text = text.substring(1, text.length() - 1);
            }
            currentTool.id = text;
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_NAME) && currentTool != null) {
            currentTool.name = trimTrailingSpace(node.text());
            // the name is known, so the buffered arguments are the tool's
            if (!argsBuffer.isEmpty()) {
                currentTool.arguments = argsBuffer.toString();
                argsBuffer.setLength(0);
            } else if (currentTool.arguments.isEmpty()) {
                currentTool.arguments = "{";
            }
            // in the results already, so streaming sees it
            if (pendingToolCall != null) {
                toolCalls.add(pendingToolCall);
                pendingToolCall = null;
                currentTool = toolCalls.get(toolCalls.size() - 1);
            }
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_ARGS) && currentTool != null) {
            // JSON arguments come whole. Tagged arguments are built from the names and values
            String text = trimTrailingSpace(node.text());
            if (!text.isEmpty() && text.charAt(0) == '{') setArgs(text);
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_ARG_OPEN)) closingQuotePending = false;
        
        if (tag.equals(ChatPegBuilder.TOOL_ARG_NAME) && currentTool != null) {
            String entry = argCount > 0 ? "," : "";
            entry += Json.quote(trim(node.text())) + ":";
            argCount++;
            if (argsEmpty()) appendArgs("{");
            appendArgs(entry);
        }
        
        if ((isArgValue || isArgStringValue) && currentTool != null) {
            String value = node.text();
            StringBuilder add = new StringBuilder();
            if (value.isEmpty() && isArgStringValue) {
                // the argument's close adds the closing quote
                add.append('"');
                closingQuotePending = true;
            } else if (!value.isEmpty() && isArgStringValue) {
                // the schema declares a string, so the value is always text
                if (!closingQuotePending) {
                    add.append('"');
                    closingQuotePending = true;
                }
                add.append(escapeJsonStringInner(value));
            } else if (!value.isEmpty()) {
                // Python scalars and containers, as JSON
                add.append(normalizeContainerValue(value));
            }
            appendArgs(add.toString());
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_ARG_CLOSE) && currentTool != null && closingQuotePending) {
            appendArgs("\"");
            closingQuotePending = false;
        }
        
        if (tag.equals(ChatPegBuilder.TOOL_CLOSE) && currentTool != null) {
            if (currentTool.name.isEmpty() && !argsBuffer.isEmpty()) {
                currentTool.arguments = argsBuffer.toString();
                argsBuffer.setLength(0);
            }
            if (closingQuotePending) {
                currentTool.arguments += "\"";
                closingQuotePending = false;
            }
            // close the open objects
            StringBuilder args = new StringBuilder(currentTool.arguments);
            for (int d = jsonBraceDepth(currentTool.arguments); d > 0; d--) args.append('}');
            currentTool.arguments = args.toString();
            // a tool call without a name is dropped
            if (pendingToolCall != null) {
                if (!currentTool.name.isEmpty()) toolCalls.add(pendingToolCall.copy());
                pendingToolCall = null;
                currentTool = null;
            }
        }
    }
    
    // ============================================================================
    // HELPERS
    // ============================================================================
    
    static boolean isSpace(char c) {
        return ChatPegBuilder.isSpace(c);
    }
    
    static String trimTrailingSpace(String s) {
        int end = s.length();
        while (end > 0 && isSpace(s.charAt(end - 1))) end--;
        return s.substring(0, end);
    }
    
    /** At most one leading space, and every trailing one */
    static String trim(String s) {
        int start = !s.isEmpty() && isSpace(s.charAt(0)) ? 1 : 0;
        return trimTrailingSpace(s.substring(start));
    }
    
    /** The number of unclosed braces, outside of strings */
    static int jsonBraceDepth(String s) {
        int depth = 0;
        boolean inString = false;
        boolean escaped = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (escaped) {
                escaped = false;
                continue;
            }
            if (c == '\\' && inString) {
                escaped = true;
                continue;
            }
            if (c == '"') {
                inString = !inString;
                continue;
            }
            if (!inString) {
                if (c == '{') depth++;
                else if (c == '}') depth--;
            }
        }
        return depth;
    }
    
    /** The string JSON-escaped, without the quotes */
    public static String escapeJsonStringInner(String s) {
        String quoted = Json.quote(s);
        return quoted.substring(1, quoted.length() - 1);
    }
    
    private static boolean isWordChar(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    }
    
    private static final String[][] PYTHON_LITERALS = {{"True", "true"}, {"False", "false"}, {"None", "null"}};
    
    /**
     * Python values as JSON: single-quoted strings get double quotes, with their escapes fixed, and {@code True},
     * {@code False} and {@code None} become JSON's. A cut-off literal such as {@code Tr} becomes {@code tr}, so a
     * streamed value only grows
     */
    static String normalizeQuotesToJson(String input) {
        StringBuilder result = new StringBuilder(input.length() + 16);
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < input.length(); i++) {
            char c = input.charAt(i);
            if (c == '\\' && i + 1 < input.length()) {
                char next = input.charAt(i + 1);
                if (inSingle) {
                    if (next == '\'') {
                        result.append('\'');
                    } else if (next == '"') {
                        result.append("\\\"");
                    } else {
                        result.append(c).append(next);
                    }
                    i++;
                    continue;
                }
                if (inDouble) {
                    result.append(c).append(next);
                    i++;
                    continue;
                }
                result.append(c);
                continue;
            }
            // raw control characters inside strings would make the JSON invalid
            if ((inSingle || inDouble) && c < 0x20) {
                result.append(escapeJsonStringInner(String.valueOf(c)));
                continue;
            }
            if (c == '"') {
                if (inSingle) {
                    result.append("\\\"");
                } else {
                    inDouble = !inDouble;
                    result.append(c);
                }
            } else if (c == '\'') {
                if (inDouble) {
                    result.append(c);
                } else {
                    inSingle = !inSingle;
                    result.append('"');
                }
            } else if (!inSingle && !inDouble && (c == 'T' || c == 'F' || c == 'N') && (i == 0 || !isWordChar(input.charAt(i - 1)))) {
                int n = 0;
                while (i + n < input.length() && isWordChar(input.charAt(i + n))) n++;
                String token = input.substring(i, i + n);
                boolean matched = false;
                for (String[] literal : PYTHON_LITERALS) {
                    if (literal[0].substring(0, Math.min(n, literal[0].length())).equals(token)) {
                        result.append(literal[1], 0, Math.min(n, literal[1].length()));
                        i += n - 1;
                        matched = true;
                        break;
                    }
                }
                if (!matched) result.append(c);
            } else {
                result.append(c);
            }
        }
        return result.toString();
    }
}
