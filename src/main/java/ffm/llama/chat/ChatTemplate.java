package ffm.llama.chat;

import ffm.llama.jinja.Template;
import ffm.llama.jinja.TemplateCaps;
import ffm.llama.json.Json;
import ffm.llama.model.LlamaModel;
import ffm.llama.model.SpecialTokens;

import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * A model's chat template, which turns messages into a prompt the way llama.cpp does.
 * <p>
 * The template is rendered by a Java port of llama.cpp's Jinja engine, with the same fixes for templates that
 * lack a feature: a system message is merged into the next one where the template has no system role, and so on.
 * A template can be used from several threads at once.
 */
public final class ChatTemplate {
    
    /** llama.cpp's template for models that have none */
    public static final String CHATML = """
            {%- for message in messages -%}
              {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
              {{- '<|im_start|>assistant\\n' -}}
            {%- endif -%}""";
    
    private record Variant(Template template, TemplateCaps caps) {
        static Variant of(String source) {
            Template template = Template.parse(source);
            return new Variant(template, TemplateCaps.of(template));
        }
    }
    
    private final Variant main;
    private final Variant toolUse;
    private final String bosToken;
    private final String eosToken;
    private final boolean addBos;
    private final boolean addEos;
    
    private ChatTemplate(Variant main, Variant toolUse, String bosToken, String eosToken, boolean addBos, boolean addEos) {
        this.main = main;
        this.toolUse = toolUse;
        this.bosToken = bosToken;
        this.eosToken = eosToken;
        this.addBos = addBos;
        this.addEos = addEos;
    }
    
    /**
     * A template from its source.
     *
     * @param source the Jinja template
     * @param bosToken the text of the model's start token, or empty
     * @param eosToken the text of the model's end token, or empty
     * @throws ffm.llama.jinja.TemplateException if the template is not valid
     */
    public static ChatTemplate of(String source, String bosToken, String eosToken) {
        return new ChatTemplate(Variant.of(patch(source)), null, bosToken == null ? "" : bosToken, eosToken == null ? "" : eosToken, false, false);
    }
    
    /**
     * The model's own template, with its tool-use variant if it has one, or ChatML if it has none.
     *
     * @param model the model
     * @throws ffm.llama.jinja.TemplateException if the model's template is not valid
     */
    public static ChatTemplate of(LlamaModel model) {
        return of(model, null);
    }
    
    /**
     * A template for a model, with its special tokens.
     *
     * @param model the model
     * @param source the template, or null for the model's own
     */
    public static ChatTemplate of(LlamaModel model, String source) {
        String mainSource = source;
        String toolSource = null;
        if (mainSource == null || mainSource.isEmpty()) {
            mainSource = model.getChatTemplate();
            toolSource = model.getChatTemplate("tool_use");
        }
        if (mainSource == null || mainSource.isEmpty() || mainSource.equals("chatml")) {
            mainSource = toolSource != null && !toolSource.isEmpty() ? toolSource : CHATML;
        }
        SpecialTokens special = model.getSpecialTokens();
        String bos = special.bos() >= 0 ? model.tokenToString(special.bos()) : "";
        String eos = special.eos() >= 0 ? model.tokenToString(special.eos()) : "";
        Variant tools = null;
        if (toolSource != null && !toolSource.isEmpty()) {
            try {
                tools = Variant.of(patch(toolSource));
            } catch (RuntimeException e) {
                // llama.cpp ignores a tool-use template it cannot parse
            }
        }
        return new ChatTemplate(Variant.of(patch(mainSource)), tools, bos, eos, special.addBos(), special.addEos());
    }
    
    /** GPT-OSS's template refuses its own messages without this fix from llama.cpp */
    private static String patch(String source) {
        if (source.contains("<|channel|>") && source.contains("in message.content or")) {
            source = source.replace("{%- if \"<|channel|>analysis<|message|>\" in message.content or "
                    + "\"<|channel|>final<|message|>\" in message.content %}", "{%- if false %}");
        }
        return source;
    }
    
    /** What the main template can do */
    public TemplateCaps getCaps() {
        return main.caps;
    }
    
    /** The main template's source */
    public String getSource() {
        return main.template.getSource();
    }
    
    /** Whether the model has a separate template for requests with tools */
    public boolean hasToolUseTemplate() {
        return toolUse != null;
    }
    
    public String getBosToken() {
        return bosToken;
    }
    
    public String getEosToken() {
        return eosToken;
    }
    
    /**
     * Render a prompt.
     *
     * @param request the messages, tools and options
     * @return the prompt
     * @throws ffm.llama.jinja.TemplateException if the template fails, also when it refuses the messages
     */
    public ChatPrompt apply(ChatRequest request) {
        Variant variant = !request.getTools().isEmpty() && toolUse != null ? toolUse : main;
        String source = variant.template.getSource();
        TemplateCaps caps = variant.caps;
        
        List<Message> messages = request.getMessages();
        if (source.contains("You have access to the following functions in JSONSchema format")) {
            // StepFun: leftover whitespace drives the model into reasoning loops
            messages = messages.stream().map(ChatTemplate::trimmed).toList();
        }
        List<String> mediaMarkers = new ArrayList<>();
        for (Message message : messages) {
            for (ContentPart part : message.contentParts()) {
                if (part.isMedia() && !mediaMarkers.contains(part.text())) mediaMarkers.add(part.text());
            }
        }
        List<Object> json = normalize(caps, messages.stream().map(m -> (Object) toJson(m)).toList());
        
        if (!source.contains("<|channel|>")) {
            for (Object m : json) {
                Map<String, Object> message = map(m);
                if ("developer".equals(message.get("role"))) message.put("role", "system");
            }
        }
        if (!caps.supportsSystemRole() && !json.isEmpty() && "system".equals(map(json.getFirst()).get("role"))) {
            if (json.size() > 1) {
                Map<String, Object> second = map(json.get(1));
                second.put("content", text(map(json.getFirst()).get("content")) + "\n" + text(second.get("content")));
            }
            json.removeFirst();
        }
        if (caps.supportsToolCalls()) {
            for (Object m : json) {
                Map<String, Object> message = map(m);
                if (message.containsKey("tool_calls") && !message.containsKey("content")) message.put("content", "");
            }
        }
        if (caps.supportsObjectArguments()) {
            for (Object m : json) {
                Object calls = map(m).get("tool_calls");
                if (!(calls instanceof List<?> list)) continue;
                for (Object call : list) {
                    Object function = map(call).get("function");
                    if (function instanceof Map<?, ?> f && f.get("arguments") instanceof String arguments) {
                        try {
                            map(function).put("arguments", Json.parse(arguments));
                        } catch (RuntimeException e) {
                            throw new IllegalArgumentException("Failed to parse tool call arguments as JSON: " + e.getMessage(), e);
                        }
                    }
                }
            }
        }
        
        ZonedDateTime now = request.getNow() != null ? request.getNow() : ZonedDateTime.now();
        Map<String, Object> extra = new LinkedHashMap<>();
        extra.put("datetime", DateTimeFormatter.ofPattern("MMM dd yyyy", Locale.US).format(now));
        extra.put("date_string", DateTimeFormatter.ofPattern("dd MMM yyyy", Locale.US).format(now));
        extra.putAll(request.getTemplateArguments());
        
        List<Template.Part> prompt = render(variant, request, json, extra, mediaMarkers, now, request.isAddGenerationPrompt());
        // What the template adds for the answer, also when the prompt leaves it out, to find where the answer starts
        String with = join(request.isAddGenerationPrompt() ? prompt : render(variant, request, json, extra, mediaMarkers, now, true));
        String without = join(request.isAddGenerationPrompt() ? render(variant, request, json, extra, mediaMarkers, now, false) : prompt);
        int prefix = 0;
        int min = Math.min(with.length(), without.length());
        while (prefix < min && with.charAt(prefix) == without.charAt(prefix)) prefix++;
        return new ChatPrompt(prompt, with.substring(prefix));
    }
    
    private List<Template.Part> render(Variant variant, ChatRequest request, List<Object> messages, Map<String, Object> extra, List<String> mediaMarkers,
                                       ZonedDateTime now, boolean addGenerationPrompt) {
        Map<String, Object> inputs = new LinkedHashMap<>();
        inputs.put("messages", copy(messages));
        inputs.put("bos_token", bosToken);
        inputs.put("eos_token", eosToken);
        inputs.put("enable_thinking", request.isEnableThinking());
        if (!request.getTools().isEmpty()) inputs.put("tools", toolsJson(request.getTools()));
        inputs.putAll(copy(extra));
        if (addGenerationPrompt) inputs.put("add_generation_prompt", true);
        if (request.getPreserveReasoning() != null) inputs.put("preserve_reasoning", request.getPreserveReasoning());
        if (request.getReasoningEffort() != null && !request.getReasoningEffort().isEmpty()) inputs.put("reasoning_effort", request.getReasoningEffort());
        
        Template.Variables vars = new Template.Variables();
        if (inputs.get("preserve_reasoning") instanceof Boolean enabled) {
            vars.trusted("preserve_thinking", enabled).trusted("clear_thinking", !enabled)
                    .trusted("truncate_history_thinking", !enabled).trusted("drop_thinking", !enabled);
        }
        if (inputs.get("reasoning_effort") instanceof String effort && !effort.isEmpty()) {
            vars.trusted("reasoning_effort", effort).trusted("reasoning_strength", effort);
        }
        inputs.forEach(vars::input);
        vars.markMedia("messages", mediaMarkers);
        vars.trusted("bos_token", bosToken).trusted("eos_token", eosToken);
        
        List<Template.Part> parts = new ArrayList<>(variant.template.renderParts(vars, now));
        if (addBos && !parts.isEmpty() && !bosToken.isEmpty()) {
            Template.Part first = parts.getFirst();
            if (!first.fromInput() && first.text().startsWith(bosToken)) {
                parts.set(0, new Template.Part(first.text().substring(bosToken.length()), false, false));
            }
        }
        if (addEos && !parts.isEmpty() && !eosToken.isEmpty()) {
            Template.Part last = parts.getLast();
            if (!last.fromInput() && last.text().endsWith(eosToken)) {
                parts.set(parts.size() - 1, new Template.Part(last.text().substring(0, last.text().length() - eosToken.length()), false, false));
            }
        }
        parts.removeIf(p -> p.text().isEmpty());
        return parts;
    }
    
    private static String join(List<Template.Part> parts) {
        StringBuilder out = new StringBuilder();
        for (Template.Part part : parts) out.append(part.text());
        return out.toString();
    }
    
    private static Message trimmed(Message m) {
        List<ContentPart> parts = m.contentParts().stream().map(p -> p.type().equals("text") ? ContentPart.text(p.text().strip()) : p).toList();
        return new Message(m.role(), m.content().strip(), parts, m.reasoningContent().strip(), m.toolCalls(), m.toolName(), m.toolCallId());
    }
    
    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Object value) {
        return (Map<String, Object>) value;
    }
    
    private static String text(Object value) {
        return value instanceof String s ? s : value == null ? "" : Json.write(value);
    }
    
    /** A deep copy, since a render may change the lists and maps it gets */
    private static <T> T copy(T value) {
        @SuppressWarnings("unchecked")
        T copy = (T) copyAny(value);
        return copy;
    }
    
    private static Object copyAny(Object value) {
        if (value instanceof Map<?, ?> map) {
            Map<String, Object> out = new LinkedHashMap<>();
            map.forEach((k, v) -> out.put(String.valueOf(k), copyAny(v)));
            return out;
        }
        if (value instanceof List<?> list) {
            List<Object> out = new ArrayList<>();
            for (Object item : list) out.add(copyAny(item));
            return out;
        }
        return value;
    }
    
    static List<Object> toolsJson(List<ChatTool> tools) {
        List<Object> out = new ArrayList<>();
        for (ChatTool tool : tools) {
            Map<String, Object> function = new LinkedHashMap<>();
            function.put("name", tool.name());
            function.put("description", tool.description());
            function.put("parameters", Json.parse(tool.parameters()));
            Map<String, Object> entry = new LinkedHashMap<>();
            entry.put("type", "function");
            entry.put("function", function);
            out.add(entry);
        }
        return out;
    }
    
    /** A message as llama.cpp gives it to templates, in OpenAI's shape */
    static Map<String, Object> toJson(Message m) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("role", m.role());
        if (!m.content().isEmpty()) {
            out.put("content", m.content());
        } else if (!m.contentParts().isEmpty()) {
            if (m.containsMedia()) {
                out.put("content", concat(m.contentParts().stream().map(p -> (Object) Map.of("type", p.type(), "text", p.text())).toList()));
            } else {
                List<Object> parts = new ArrayList<>();
                for (ContentPart part : m.contentParts()) {
                    Map<String, Object> p = new LinkedHashMap<>();
                    p.put("type", part.type());
                    p.put("text", part.text());
                    parts.add(p);
                }
                out.put("content", parts);
            }
        } else {
            out.put("content", "");
        }
        if (!m.reasoningContent().isEmpty()) out.put("reasoning_content", m.reasoningContent());
        if (!m.toolName().isEmpty()) out.put("name", m.toolName());
        if (!m.toolCallId().isEmpty()) out.put("tool_call_id", m.toolCallId());
        if (!m.toolCalls().isEmpty()) {
            List<Object> calls = new ArrayList<>();
            for (ToolCall call : m.toolCalls()) {
                Map<String, Object> function = new LinkedHashMap<>();
                function.put("name", call.name());
                function.put("arguments", call.arguments());
                Map<String, Object> c = new LinkedHashMap<>();
                c.put("type", "function");
                c.put("function", function);
                if (call.id() != null && !call.id().isEmpty()) c.put("id", call.id());
                calls.add(c);
            }
            out.put("tool_calls", calls);
        }
        return out;
    }
    
    /** Content as a string or as typed parts, whichever the template reads */
    static List<Object> normalize(TemplateCaps caps, List<Object> messages) {
        boolean onlyString = caps.supportsStringContent() && !caps.supportsTypedContent();
        boolean onlyTyped = !caps.supportsStringContent() && caps.supportsTypedContent();
        List<Object> out = new ArrayList<>();
        for (Object m : messages) {
            Map<String, Object> message = map(copyAny(m));
            Object content = message.get("content");
            if (onlyTyped && content instanceof String s) {
                Map<String, Object> part = new LinkedHashMap<>();
                part.put("type", "text");
                part.put("text", s);
                message.put("content", new ArrayList<>(List.of(part)));
            } else if (onlyString && content instanceof List<?> parts) {
                message.put("content", concat(parts));
            }
            out.add(message);
        }
        return out;
    }
    
    /** Join parts with newlines, but none before or after a media marker */
    private static String concat(List<?> parts) {
        StringBuilder text = new StringBuilder();
        boolean lastWasMedia = false;
        for (Object p : parts) {
            Map<?, ?> part = (Map<?, ?>) p;
            Object type = part.get("type");
            boolean newline;
            if ("text".equals(type)) {
                newline = !lastWasMedia && !text.isEmpty();
                lastWasMedia = false;
            } else if ("media_marker".equals(type)) {
                newline = false;
                lastWasMedia = true;
            } else {
                continue;
            }
            if (newline) text.append('\n');
            Object t = part.get("text");
            text.append(t == null ? "" : t);
        }
        return text.toString();
    }
}
