package ffm.llama.chat;

/**
 * The templates that llama.cpp reads with code of its own instead of its differential autoparser, found as
 * llama.cpp's {@code common_chat_template_detect_dialect} finds them (common/parsers/*.cpp).
 */
final class Dialects {
    
    private Dialects() {}
    
    /** @return the dialect, or null for a template that the autoparser reads */
    static Dialect detect(String src) {
        // the first match wins, in llama.cpp's order
        if (has(src, "You are Apertus 1.5 Omni") && has(src, "<|inner_prefix|>") && has(src, "<|tools_prefix|>")) return new ApertusDialect();
        if (has(src, "[SYSTEM_PROMPT]") && has(src, "[TOOL_CALLS]") && has(src, "[ARGS]") && !has(src, "[CALL_ID]")) return new Ministral3Dialect();
        if (has(src, "chat_format=llm-jp-harmony-v1")) return new LlmJpHarmonyDialect();
        if (has(src, "<|channel|>") && has(src, "<|constrain|>xml") && has(src, "rfl:parameter")) return new HarmonyXmlDialect();
        if (has(src, "<|channel|>")) return new GptOssDialect();
        if (has(src, "<atem:function_calls>") && has(src, "<|eom|>")) return new MuseDialect(src);
        if (has(src, "<|channel_start|>") && has(src, "<toolcalls>")) return new OlalaDialect();
        if (has(src, ">>>all") && has(src, ">>>${recipient}")) return new FunctionaryDialect();
        if (has(src, "<|tool_calls_section_begin|>") && has(src, "<|tool_call_begin|>")) return new KimiK2Dialect();
        if (has(src, "<|open|>") && has(src, "<|close|>") && has(src, "<|end_of_msg|>")) return new KimiK3Dialect();
        if (has(src, "<|ifm|im_start|>") && has(src, "<ifm|tool_calls>")) return new K2HorizonDialect();
        if (has(src, "<role>ASSISTANT</role>") && has(src, "<arg_key>")) return new Ling3Dialect();
        if (has(src, "<|START_TEXT|>") && has(src, "<|START_ACTION|>")) return new Cohere2MoeDialect();
        if (has(src, "<|tool_list_start|>") && has(src, "<|tool_list_end|>")) return new Lfm2Dialect(true);
        if (has(src, "List of tools: ") && !has(src, "<|tool_list_start|>")) return new Lfm2Dialect(false);
        if (has(src, "<|role_sep|>") && has(src, "<|message_sep|>") && !has(src, "<|function_call|>")) return new GigaChatDialect();
        if (has(src, "]<]minimax[>[") && has(src, "<tool_call>") && has(src, "<invoke name=")) return new MiniMaxM3Dialect();
        if ((has(src, "dsml_token") && has(src, "DSML") && (has(src, "function_calls") || has(src, "tool_calls"))) || has(src, "｜DSML｜ calls>")) {
            return new DeepSeekDialect(src);
        }
        if (has(src, "'<|tool_call>call:'")) return new Gemma4Dialect();
        if (has(src, "Tool usage guidelines:") && has(src, "<function name=\"") && has(src, "<param name=\"")) return new MiniCpm5Dialect();
        if (has(src, "[source_lang_code]") && has(src, "[target_lang_code]")) return new TranslateGemmaDialect();
        if (has(src, "<tool_call>") && has(src, "<function=") && has(src, "<parameter=")
                && !has(src, "'<tool_call><function=' ~ tool_call.name ~ '>'")) return new Qwen3CoderDialect();
        if (has(src, "<|message_user|>") && has(src, "<|content_image|>")) return new InklingDialect();
        return null;
    }
    
    private static boolean has(String src, String text) {
        return src.contains(text);
    }
}
