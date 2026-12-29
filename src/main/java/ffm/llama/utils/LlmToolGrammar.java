package ffm.llama.utils;

import ffm.llama.message.ChatMessage;
import ffm.llama.message.LlmMessage;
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
    
    public static String injectTools(LlmChatTemplate template, String toolsJson) {
        if (toolsJson == null || toolsJson.isEmpty()) return "";
        
        return switch (template) {
            
            // --- THE MISTRAL BLOCK ---
            // Ministral/Mistral is extremely picky: No spaces between the tags and JSON.
            case MISTRAL_V1, MISTRAL_V3, MISTRAL_V3_TEKKEN, MISTRAL_V7, MISTRAL_V7_TEKKEN ->
                    "[AVAILABLE_TOOLS]" + toolsJson.trim() + "[/AVAILABLE_TOOLS]";
            
            // --- THE LLAMA & CHATML BLOCK ---
            case LLAMA_3, LLAMA4, CHATML, ORION, OPENCHAT, SOLAR_OPEN ->
                    "\n\n# Tools\nYou have access to these functions. To call one, respond with JSON.\n" + toolsJson;
            
            // --- THE PHI BLOCK ---
            case PHI_3, PHI_4 -> "\n\n## Tools\nAvailable for use when necessary:\n" + toolsJson;
            
            // --- THE DEEPSEEK BLOCK ---
            case DEEPSEEK, DEEPSEEK_2, DEEPSEEK_3 -> "\nTools available:\n" + toolsJson + "\n\n";
            
            // --- THE COMMAND-R BLOCK ---
            case COMMAND_R -> "\n<TOOL_DEFINITION>\n" + toolsJson + "\n</TOOL_DEFINITION>";
            
            // --- THE IBM GRANITE BLOCK ---
            case GRANITE_3_X, GRANITE_4_0 -> "\n<tools>\n" + toolsJson + "\n</tools>";
            
            // --- THE CHATGLM & BAILING BLOCK ---
            case CHATGLM_3, CHATGLM_4, GLMEDGE, BAILING, BAILING2, BAILING_THINK, HUNYUAN_MOE, HUNYUAN_DENSE ->
                    "\n[TOOL_DEFINITION]\n" + toolsJson + "\n[/TOOL_DEFINITION]";
            
            // --- THE OPENAI_MOE / GPT-OSS BLOCK ---
            case OPENAI_MOE -> "## Functions\n\n" + toolsJson + "\n\n";
            
            default -> "\n\nAvailable tools:\n" + toolsJson + "\n";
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
