package ffm.llama.chat;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** TranslateGemma: no tools or reasoning, user messages in its own content schema (common/parsers/translate-gemma.cpp) */
final class TranslateGemmaDialect extends Dialect {
    
    @Override
    String name() {
        return "TranslateGemma";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        // default to the template arguments, or en-GB
        String srcLang = inputs.extraContext.get("source_lang_code") instanceof String s ? s : "en-GB";
        String tgtLang = inputs.extraContext.get("target_lang_code") instanceof String s ? s : "en-GB";
        
        List<Object> messages = copy(inputs.messages);
        for (Object m : messages) {
            Map<String, Object> message = map(m);
            if (!"user".equals(message.get("role"))) continue;
            StringBuilder text = new StringBuilder();
            Object content = message.get("content");
            if (content instanceof String s) {
                text.append(s);
            } else if (content instanceof List<?> parts) {
                for (Object part : parts) {
                    if (!text.isEmpty()) text.append("\n");
                    text.append(string(map(part).get("text")));
                }
            }
            Map<String, Object> part = new LinkedHashMap<>();
            part.put("type", "text");
            part.put("text", text.toString());
            part.put("source_lang_code", srcLang);
            part.put("target_lang_code", tgtLang);
            message.put("content", new ArrayList<>(List.of(part)));
        }
        
        data.prompt = new ArrayList<>(tmpl.apply(inputs, messages));
        data.generationPrompt = tmpl.generationPrompt(inputs, messages);
        data.supportsThinking = false;
        
        if (inputs.hasContinuation()) {
            data.generationPrompt = "<start_of_turn>model\n" + inputs.continueMsg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        String gen = data.generationPrompt;
        data.parser = build(p -> p.literal(gen).then(p.content(p.rest())));
        return data;
    }
}
