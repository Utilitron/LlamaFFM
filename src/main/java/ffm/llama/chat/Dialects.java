package ffm.llama.chat;

/**
 * The templates that llama.cpp reads with code of its own instead of its differential autoparser, found as
 * llama.cpp's {@code common_chat_template_detect_dialect} finds them (common/parsers/*.cpp).
 */
final class Dialects {
    
    private Dialects() {}
    
    /** @return the dialect's name as llama.cpp gives it, or null for a template that the autoparser reads */
    static String detect(String src) {
        // the first match wins, in llama.cpp's order
        if (has(src, "You are Apertus 1.5 Omni") && has(src, "<|inner_prefix|>") && has(src, "<|tools_prefix|>")) return "Apertus 1.5";
        if (has(src, "[SYSTEM_PROMPT]") && has(src, "[TOOL_CALLS]") && has(src, "[ARGS]") && !has(src, "[CALL_ID]")) return "Ministral/Magistral Large 3";
        if (has(src, "chat_format=llm-jp-harmony-v1")) return "LLM-jp Harmony v1";
        if (has(src, "<|channel|>") && has(src, "<|constrain|>xml") && has(src, "rfl:parameter")) return "Harmony XML";
        if (has(src, "<|channel|>")) return "GPT-OSS";
        if (has(src, "<atem:function_calls>") && has(src, "<|eom|>")) return "Muse";
        if (has(src, "<|channel_start|>") && has(src, "<toolcalls>")) return "Olala";
        if (has(src, ">>>all") && has(src, ">>>${recipient}")) return "Functionary v3.2";
        if (has(src, "<|tool_calls_section_begin|>") && has(src, "<|tool_call_begin|>")) return "Kimi K2 Thinking";
        if (has(src, "<|open|>") && has(src, "<|close|>") && has(src, "<|end_of_msg|>")) return "Kimi K3";
        if (has(src, "<|ifm|im_start|>") && has(src, "<ifm|tool_calls>")) return "K2 Horizon";
        if (has(src, "<role>ASSISTANT</role>") && has(src, "<arg_key>")) return "Ling 3.0 (Bailing V3)";
        if (has(src, "<|START_TEXT|>") && has(src, "<|START_ACTION|>")) return "Cohere2 MoE";
        if (has(src, "<|tool_list_start|>") && has(src, "<|tool_list_end|>")) return "LFM2";
        if (has(src, "List of tools: ") && !has(src, "<|tool_list_start|>")) return "LFM2.5";
        if (has(src, "<|role_sep|>") && has(src, "<|message_sep|>") && !has(src, "<|function_call|>")) return "GigaChatV3";
        if (has(src, "]<]minimax[>[") && has(src, "<tool_call>") && has(src, "<invoke name=")) return "MiniMax-M3";
        if ((has(src, "dsml_token") && has(src, "DSML") && (has(src, "function_calls") || has(src, "tool_calls"))) || has(src, "｜DSML｜ calls>")) {
            return "DeepSeek V3.2/V4/V4.1";
        }
        if (has(src, "'<|tool_call>call:'")) return "Gemma4";
        if (has(src, "Tool usage guidelines:") && has(src, "<function name=\"") && has(src, "<param name=\"")) return "MiniCPM5";
        if (has(src, "[source_lang_code]") && has(src, "[target_lang_code]")) return "TranslateGemma";
        if (has(src, "<tool_call>") && has(src, "<function=") && has(src, "<parameter=")
                && !has(src, "'<tool_call><function=' ~ tool_call.name ~ '>'")) return "Qwen3-Coder";
        if (has(src, "<|message_user|>") && has(src, "<|content_image|>")) return "Inkling";
        return null;
    }
    
    private static boolean has(String src, String text) {
        return src.contains(text);
    }
}
