package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.ChatPegMapper;
import ffm.llama.chat.peg.Parser;
import ffm.llama.chat.peg.PegArena;
import ffm.llama.chat.peg.PegTokens;
import ffm.llama.grammar.JsonSchema;
import ffm.llama.grammar.JsonSchemaGrammar;
import ffm.llama.jinja.Template;
import ffm.llama.jinja.TemplateCaps;
import ffm.llama.json.Json;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.BiConsumer;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * A chat format that llama.cpp reads with code of its own instead of its differential autoparser, a port of
 * llama.cpp's {@code common_chat_dialect} (common/parsers/*.cpp).
 */
abstract class Dialect {

    /** The dialect's name, as llama.cpp gives it */
    abstract String name();

    /** The prompt, parser and grammar for a request, as the dialect's {@code init} */
    abstract Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs);

    /** The template's capabilities, where the template does not show them itself */
    TemplateCaps adjustCaps(TemplateCaps caps) {
        return caps;
    }

    /** Renders the template, as llama.cpp's common_chat_template_direct_apply_impl and generation_prompt_impl */
    interface Renderer {
        String source();

        /**
         * @param messages the messages to render instead of the request's, already fit for the template, or null
         * @param tools    the tools to render instead of the request's, or null
         * @param extra    more template variables, or null
         */
        List<Template.Part> apply(ChatTemplate.GenerationParams inputs, List<Object> messages, List<Object> tools, Map<String, Object> extra);

        String generationPrompt(ChatTemplate.GenerationParams inputs, List<Object> messages, List<Object> tools, Map<String, Object> extra);

        default List<Template.Part> apply(ChatTemplate.GenerationParams inputs) {
            return apply(inputs, null, null, null);
        }

        default List<Template.Part> apply(ChatTemplate.GenerationParams inputs, List<Object> messages) {
            return apply(inputs, messages, null, null);
        }

        default String generationPrompt(ChatTemplate.GenerationParams inputs) {
            return generationPrompt(inputs, null, null, null);
        }

        default String generationPrompt(ChatTemplate.GenerationParams inputs, List<Object> messages) {
            return generationPrompt(inputs, messages, null, null);
        }
    }

    /** What llama.cpp's {@code common_chat_params} hold */
    static final class Params {
        List<Template.Part> prompt = new ArrayList<>();
        String generationPrompt = "";
        Supplier<ChatPegMapper> mapper = ChatPegMapper::new;
        boolean supportsThinking;
        String thinkingStartTag = "";
        List<String> thinkingEndTags = new ArrayList<>();
        List<String> preservedTokens = new ArrayList<>();
        List<String> additionalStops = new ArrayList<>();
        PegArena parser;
        String grammar = "";
        boolean grammarLazy;
        List<GrammarTrigger> grammarTriggers = new ArrayList<>();

        /** Add template text at the end of the prompt */
        void append(String text) {
            if (text.isEmpty()) return;
            if (!prompt.isEmpty() && !prompt.getLast().fromInput() && !prompt.getLast().media()) {
                Template.Part last = prompt.getLast();
                prompt.set(prompt.size() - 1, new Template.Part(last.text() + text, false, false));
            } else {
                prompt.add(new Template.Part(text, false, false));
            }
        }

        /** The grammar from the parser */
        void buildGrammar() {
            buildGrammar(grammarLazy);
        }
        
        /** The grammar from the parser, lazy or not whatever the sampler does */
        void buildGrammar(boolean lazy) {
            PegArena arena = parser;
            grammar = JsonSchemaGrammar.build(builder -> arena.buildGrammar(builder, lazy));
        }

        ChatPrompt toPrompt() {
            return new ChatPrompt(prompt, generationPrompt, parser, grammar, grammarLazy, grammarTriggers, preservedTokens, additionalStops,
                    thinkingStartTag, thinkingEndTags, supportsThinking, mapper);
        }
    }

    // ============================================================================
    // Helpers shared by the dialects (common/parsers/parsers.cpp)
    // ============================================================================

    static PegArena build(ChatTemplate.GenerationParams inputs, Function<ChatPegBuilder, Parser> fn) {
        return ChatPegBuilder.build(inputs.specials, fn);
    }

    static PegArena build(Function<ChatPegBuilder, Parser> fn) {
        return ChatPegBuilder.build(PegTokens.NONE, fn);
    }

    static boolean hasTools(List<Object> tools) {
        return tools != null && !tools.isEmpty();
    }

    static boolean hasResponseFormat(ChatTemplate.GenerationParams inputs) {
        return inputs.jsonSchema instanceof Map<?, ?> m && !m.isEmpty();
    }

    static Map<String, Object> map(Object value) {
        return ChatPegBuilder.object(value);
    }

    static String string(Object value) {
        return value instanceof String s ? s : "";
    }

    /** The function tools, with their index among all tools, as llama.cpp's foreach_function */
    static void foreachFunction(List<Object> tools, BiConsumer<Integer, Map<String, Object>> fn) {
        if (tools == null) return;
        for (int i = 0; i < tools.size(); i++) {
            Map<String, Object> tool = map(tools.get(i));
            if (!"function".equals(tool.get("type")) || !tool.containsKey("function")) continue;
            fn.accept(i, tool);
        }
    }

    /** A function's parameters */
    interface ParameterFn {
        void accept(int index, JsonSchema.Property param);
    }

    /** The parameters of a function tool, as llama.cpp's foreach_parameter */
    static void foreachParameter(Map<String, Object> function, ParameterFn fn) {
        JsonSchema doc = JsonSchema.of(ChatPegBuilder.toolParameters(function));
        if (doc.root.kind != JsonSchema.Kind.OBJECT) return;
        for (int i = 0; i < doc.root.properties.size(); i++) fn.accept(i, doc.root.properties.get(i));
    }

    static Map<String, Object> function(Map<String, Object> tool) {
        return map(tool.get("function"));
    }

    static String functionName(Map<String, Object> tool) {
        return string(function(tool).get("name"));
    }

    static Map<String, Object> toolParameters(Map<String, Object> tool) {
        return ChatPegBuilder.toolParameters(function(tool));
    }

    /** Replace the last occurrence of a text in the template's own parts, as llama.cpp's common_chat_prompt::replace_last */
    static void replaceLast(List<Template.Part> parts, String from, String to) {
        for (int i = parts.size() - 1; i >= 0; i--) {
            Template.Part part = parts.get(i);
            if (part.fromInput() || part.media()) continue;
            int pos = part.text().lastIndexOf(from);
            if (pos >= 0) {
                parts.set(i, new Template.Part(part.text().substring(0, pos) + to + part.text().substring(pos + from.length()), false, false));
                return;
            }
        }
    }
    
    /** The prompt's text */
    static String text(List<Template.Part> parts) {
        StringBuilder out = new StringBuilder();
        for (Template.Part part : parts) out.append(part.text());
        return out.toString();
    }
    
    /** Reasoning in the "thinking" field, as GPT-OSS's template reads it */
    static List<Object> reasoningAsThinking(List<Object> messages) {
        List<Object> adjusted = new ArrayList<>();
        for (Object m : messages) {
            Map<String, Object> msg = new java.util.LinkedHashMap<>(map(m));
            if (msg.get("reasoning_content") instanceof String reasoning) {
                msg.put("thinking", reasoning);
                if (msg.get("tool_calls") instanceof List<?> calls && !calls.isEmpty()) msg.remove("content");
            }
            adjusted.add(msg);
        }
        return adjusted;
    }
    
    /** A deep copy of JSON values */
    @SuppressWarnings("unchecked")
    static <T> T copy(T value) {
        return (T) Json.parse(Json.write(value));
    }
}
