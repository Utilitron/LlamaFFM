package ffm.llama.utils;

import ffm.llama.message.ChatMessage;
import ffm.llama.message.LlmMessage;
import ffm.llama.message.LlmToolMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.utils.TemplateDetector.LlmChatTemplate;

import java.util.ArrayList;
import java.util.List;

/**
 * Handles the specific 'dialects' of tool injection for various LLM architectures.
 * This ensures the model weights recognize tool definitions as functional constraints
 * rather than just plain text.
 */
public class LlmToolGrammar {
    
    /** End marker the Mistral templates write after each assistant message */
    public static final String MISTRAL_EOS = "</s>";
    
    private static final String THINK_END = "</think>";
    private static final String TOOL_RESPONSE = "<tool_response>";
    
    /** Tells models without a format of their own how to write a call */
    private static final String CALL_FORMAT =
            " To call a function, reply with only a JSON object: {\"name\": <function-name>, \"arguments\": <args-json-object>}";
    
    public static String injectTools(LlmChatTemplate template, String toolsJson) {
        if (toolsJson == null || toolsJson.isEmpty()) return "";
        
        return switch (template) {
            
            // --- THE MISTRAL BLOCK ---
            // Ministral/Mistral is extremely picky: No spaces between the tags and JSON.
            case MISTRAL_V1, MISTRAL_V3, MISTRAL_V3_TEKKEN, MISTRAL_V7, MISTRAL_V7_TEKKEN ->
                    "[AVAILABLE_TOOLS]" + toolsJson.trim() + "[/AVAILABLE_TOOLS]";
            
            // --- THE LLAMA & CHATML BLOCK ---
            // The format Qwen and Granite 4 models are trained on
            case CHATML, GRANITE_4_0 -> "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + toolsJson + "\n</tools>\n\n"
                    + "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
                    + "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
            
            // The wording of Llama's own template, which asks for "parameters"
            case LLAMA_3, LLAMA4 ->
                    "\n\nYou have access to the following functions. To call a function, please respond with JSON for a function call. "
                    + "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}. "
                    + "Do not use variables.\n\n" + toolsJson;
            
            case ORION, OPENCHAT, SOLAR_OPEN ->
                    "\n\n# Tools\nYou have access to these functions." + CALL_FORMAT + "\n" + toolsJson;
            
            // --- THE PHI BLOCK ---
            case PHI_3, PHI_4 -> "\n\n## Tools\nAvailable for use when necessary:\n" + toolsJson + "\n" + CALL_FORMAT;
            
            // --- THE DEEPSEEK BLOCK ---
            case DEEPSEEK, DEEPSEEK_2, DEEPSEEK_3 -> "\nTools available:\n" + toolsJson + "\n" + CALL_FORMAT + "\n\n";
            
            // --- THE COMMAND-R BLOCK ---
            case COMMAND_R -> "\n<TOOL_DEFINITION>\n" + toolsJson + "\n</TOOL_DEFINITION>\n"
                    + "To call tools, reply with only: <|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": <tool-name>, \"parameters\": <args-json-object>}]<|END_ACTION|>";
            
            // --- THE IBM GRANITE BLOCK ---
            // The wording of Granite's own template
            case GRANITE_3_X -> "\nYou have access to the following tools. When a tool is required to answer the user's query, "
                    + "respond only with <|tool_call|> followed by a JSON list of tools used, each written as "
                    + "{\"name\": <function-name>, \"arguments\": <args-json-object>}.\n" + toolsJson;
            
            // --- THE CHATGLM & BAILING BLOCK ---
            case CHATGLM_3, CHATGLM_4, GLMEDGE, BAILING, BAILING2, BAILING_THINK, HUNYUAN_MOE, HUNYUAN_DENSE ->
                    "\n[TOOL_DEFINITION]\n" + toolsJson + "\n[/TOOL_DEFINITION]\n" + CALL_FORMAT;
            
            // --- THE OPENAI_MOE / GPT-OSS BLOCK ---
            case OPENAI_MOE -> "## Functions\n\n" + toolsJson + "\n" + CALL_FORMAT + "\n\n";
            
            default -> "\n\nAvailable tools:\n" + toolsJson + "\n" + CALL_FORMAT + "\n";
        };
    }
    
    /**
     * Whether llama.cpp's built-in template would write tool results as assistant text
     */
    public static boolean needsToolResultFolding(LlmChatTemplate template) {
        return switch (template) {
            case MISTRAL_V1, MISTRAL_V3, MISTRAL_V3_TEKKEN, MISTRAL_V7, MISTRAL_V7_TEKKEN -> true;
            default -> false;
        };
    }
    
    /**
     * Whether tool results must be sent as user messages. ChatML models such as Qwen are trained that way.
     * For the other templates, llama.cpp drops tool messages, writes them as the model's own words,
     * or gives them a role that the model does not know. Gemma then answers with nothing.
     */
    public static boolean needsToolResultsFromUser(LlmChatTemplate template) {
        return switch (template) {
            case CHATML, LLAMA_2, LLAMA_2_SYS, LLAMA_2_SYS_BOS, LLAMA_2_SYS_STRIP, ORION, VICUNA, VICUNA_ORCA,
                 DEEPSEEK, DEEPSEEK_2, DEEPSEEK_3, DEEPSEEK_OCR, COMMAND_R, MINICPM, EXAONE_3, RWKV_WORLD,
                 GIGACHAT, YANDEX, SMOLVLM, HUNYUAN_DENSE, GROK_2,
                 GEMMA, PHI_3, PHI_4, FALCON_3, ZEPHYR, MONARCH, OPENCHAT, DOTS1,
                 CHATGLM_3, CHATGLM_4, GLMEDGE -> true;
            default -> false;
        };
    }
    
    /**
     * Remove the thinking from replies before the last user message, as the templates of reasoning models do.
     * Otherwise it fills the context. Thinking since then stays, because a tool call may depend on it.
     */
    public static List<LlmMessage> withoutOldThinking(List<? extends LlmMessage> history) {
        List<LlmMessage> result = new ArrayList<>(history);
        int lastUser = result.size() - 1;
        while (lastUser >= 0 && (result.get(lastUser).role() != MessageRole.USER
                || result.get(lastUser).content().startsWith(TOOL_RESPONSE))) lastUser--;
        
        for (int i = 0; i < lastUser; i++) {
            LlmMessage message = result.get(i);
            int end = message.role() == MessageRole.ASSISTANT ? message.content().lastIndexOf(THINK_END) : -1;
            if (end != -1) {
                String answer = message.content().substring(end + THINK_END.length()).stripLeading();
                result.set(i, new ChatMessage(MessageRole.ASSISTANT, answer));
            }
        }
        return result;
    }
    
    /**
     * The name that the model's template gives to a role
     */
    public static String roleName(LlmChatTemplate template, MessageRole role) {
        boolean isLlama = template == LlmChatTemplate.LLAMA_3 || template == LlmChatTemplate.LLAMA4;
        return isLlama && role == MessageRole.TOOL ? "ipython" : role.getValue();
    }
    
    /**
     * Turn each run of tool results into one user message.
     * Gemma answers several results with nothing unless each one names its tool.
     */
    public static List<LlmMessage> toolResultsFromUser(LlmChatTemplate template, List<? extends LlmMessage> history) {
        List<LlmMessage> converted = new ArrayList<>();
        boolean afterResult = false;
        for (LlmMessage message : history) {
            boolean isResult = message.role() == MessageRole.TOOL;
            if (isResult) {
                String content = template == LlmChatTemplate.GEMMA && message instanceof LlmToolMessage tool
                        ? "{\"name\": " + jsonString(tool.toolName()) + ", \"content\": " + jsonString(tool.content()) + "}"
                        : message.content();
                String result = TOOL_RESPONSE + "\n" + content + "\n</tool_response>";
                String previous = afterResult ? converted.removeLast().content() + "\n" : "";
                converted.add(new ChatMessage(MessageRole.USER, previous + result));
            } else {
                converted.add(message);
            }
            afterResult = isResult;
        }
        return converted;
    }
    
    private static String jsonString(String text) {
        StringBuilder json = new StringBuilder("\"");
        for (char c : (text == null ? "" : text).toCharArray()) {
            switch (c) {
                case '"' -> json.append("\\\"");
                case '\\' -> json.append("\\\\");
                case '\n' -> json.append("\\n");
                case '\r' -> json.append("\\r");
                case '\t' -> json.append("\\t");
                default -> {
                    if (c < ' ') json.append(String.format("\\u%04x", (int) c));
                    else json.append(c);
                }
            }
        }
        return json.append('"').toString();
    }
    
    /**
     * Fold Mistral tool results into the assistant message that made the calls:
     * <code>call&lt;/s&gt;[TOOL_RESULTS]result[/TOOL_RESULTS]answer</code>.
     * The template then adds only the role markers that belong around the whole exchange.
     */
    public static List<LlmMessage> foldToolResults(List<? extends LlmMessage> history) {
        List<LlmMessage> folded = new ArrayList<>();
        boolean afterResult = false;
        for (LlmMessage message : history) {
            boolean isResult = message.role() == MessageRole.TOOL;
            String content = isResult ? "[TOOL_RESULTS]" + message.content() + "[/TOOL_RESULTS]" : message.content();
            
            if (isResult && !afterResult && !folded.isEmpty() && folded.getLast().role() == MessageRole.ASSISTANT) {
                folded.add(new ChatMessage(MessageRole.ASSISTANT, folded.removeLast().content() + MISTRAL_EOS + content));
            } else if (afterResult && (isResult || message.role() == MessageRole.ASSISTANT)) {
                folded.add(new ChatMessage(MessageRole.ASSISTANT, folded.removeLast().content() + content));
            } else {
                folded.add(isResult ? new ChatMessage(MessageRole.ASSISTANT, content) : message);
            }
            afterResult = isResult;
        }
        return folded;
    }
}
