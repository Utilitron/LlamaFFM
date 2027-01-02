package ffm.llama.chat;

import ffm.llama.chat.peg.PegArena;
import ffm.llama.chat.peg.PegTokens;
import ffm.llama.grammar.JsonSchemaGrammar;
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
    
    private static final class Variant {
        final Template template;
        final TemplateCaps caps;
        /** The llama.cpp dialect that reads the template, or null */
        final Dialect dialect;
        /** The analysis, or the exception that ended it, once it has run */
        volatile Object analysis;
        
        Variant(Template template, TemplateCaps caps) {
            this.template = template;
            this.dialect = Dialects.detect(template.getSource());
            this.caps = dialect != null ? dialect.adjustCaps(caps) : caps;
        }
        
        static Variant of(String source) {
            Template template = Template.parse(source);
            return new Variant(template, TemplateCaps.of(template));
        }
    }
    
    /** What llama.cpp's {@code autoparser::generation_params} hold: the request, adapted to the template */
    static final class GenerationParams {
        List<Object> messages = new ArrayList<>();
        /** null when there are none */
        List<Object> tools;
        ToolChoice toolChoice = ToolChoice.AUTO;
        /** null when there is none */
        Object jsonSchema;
        boolean parallelToolCalls;
        boolean extractReasoning = true;
        boolean addGenerationPrompt;
        ChatRequest.Continuation continuation = ChatRequest.Continuation.NONE;
        Message continueMsg;
        boolean enableThinking = true;
        ZonedDateTime now;
        Map<String, Object> extraContext = new LinkedHashMap<>();
        boolean addBos;
        boolean addEos;
        List<String> mediaMarkers = List.of();
        /** The model's special tokens, which the parser matches as tokens */
        PegTokens specials = PegTokens.NONE;
        
        boolean hasContinuation() {
            return continuation != ChatRequest.Continuation.NONE && continueMsg != null && !isEmpty(continueMsg);
        }
        
        GenerationParams copy() {
            GenerationParams c = new GenerationParams();
            c.messages = messages;
            c.tools = tools;
            c.toolChoice = toolChoice;
            c.jsonSchema = jsonSchema;
            c.parallelToolCalls = parallelToolCalls;
            c.extractReasoning = extractReasoning;
            c.addGenerationPrompt = addGenerationPrompt;
            c.continuation = continuation;
            c.continueMsg = continueMsg;
            c.enableThinking = enableThinking;
            c.now = now;
            c.extraContext = extraContext;
            c.addBos = addBos;
            c.addEos = addEos;
            c.mediaMarkers = mediaMarkers;
            c.specials = specials;
            return c;
        }
    }
    
    private static boolean isEmpty(Message m) {
        return m.content().isEmpty() && m.contentParts().isEmpty() && m.toolCalls().isEmpty() && m.reasoningContent().isEmpty()
                && m.toolName().isEmpty() && m.toolCallId().isEmpty();
    }
    
    private final Variant main;
    private final Variant toolUse;
    private final String bosToken;
    private final String eosToken;
    private final boolean addBos;
    private final boolean addEos;
    private final PegTokens specials;
    
    private ChatTemplate(Variant main, Variant toolUse, String bosToken, String eosToken, boolean addBos, boolean addEos, PegTokens specials) {
        this.main = main;
        this.toolUse = toolUse;
        this.bosToken = bosToken;
        this.eosToken = eosToken;
        this.addBos = addBos;
        this.addEos = addEos;
        this.specials = specials;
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
        return new ChatTemplate(Variant.of(patch(source)), null, bosToken == null ? "" : bosToken, eosToken == null ? "" : eosToken, false, false, PegTokens.NONE);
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
        return new ChatTemplate(Variant.of(patch(mainSource)), tools, bos, eos, special.addBos(), special.addEos(), PegTokens.of(model));
    }
    
    /** This template for a model with these special tokens */
    ChatTemplate withSpecials(PegTokens tokens) {
        return new ChatTemplate(main, toolUse, bosToken, eosToken, addBos, addEos, tokens);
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
    
    /**
     * The name of the format, as llama.cpp names the templates it reads with code of its own, or null for a template
     * that llama.cpp's automatic parser reads
     */
    public String getDialect() {
        return main.dialect != null ? main.dialect.name() : null;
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
     * Render a prompt, with the parser and grammar for the model's answer, as llama.cpp's {@code common_chat_templates_apply} does
     *
     * @param request the messages, tools and options
     * @return the prompt
     * @throws ffm.llama.jinja.TemplateException if the template fails, also when it refuses the messages
     * @throws IllegalArgumentException if no parser can be worked out for the template, or a tool call's arguments are not JSON
     */
    public ChatPrompt apply(ChatRequest request) {
        boolean hasTools = !request.getTools().isEmpty();
        Variant variant = hasTools && toolUse != null ? toolUse : main;
        String source = variant.template.getSource();
        TemplateCaps caps = variant.caps;
        
        List<Message> messages = request.getMessages();
        if (source.contains("You have access to the following functions in JSONSchema format")) {
            // StepFun: leftover whitespace drives the model into reasoning loops
            messages = messages.stream().map(ChatTemplate::trimmed).toList();
        }
        GenerationParams params = new GenerationParams();
        List<String> mediaMarkers = new ArrayList<>();
        for (Message message : messages) {
            for (ContentPart part : message.contentParts()) {
                if (part.isMedia() && !mediaMarkers.contains(part.text())) mediaMarkers.add(part.text());
            }
        }
        params.mediaMarkers = mediaMarkers;
        params.messages = normalize(caps, messages.stream().map(m -> (Object) toJson(m)).toList());
        params.tools = hasTools ? toolsJson(request.getTools()) : null;
        params.toolChoice = request.getToolChoice();
        params.extractReasoning = request.isExtractReasoning();
        params.enableThinking = request.isEnableThinking();
        params.now = request.getNow() != null ? request.getNow() : ZonedDateTime.now();
        params.addGenerationPrompt = request.isAddGenerationPrompt();
        params.addBos = addBos;
        params.addEos = addEos;
        params.specials = specials;
        
        params.continuation = request.getContinuation();
        if (params.continuation != ChatRequest.Continuation.NONE) {
            params.addGenerationPrompt = false;
            if (!request.getMessages().isEmpty()) {
                // render the messages before the last, and go on with the last
                params.continueMsg = request.getMessages().getLast();
                params.messages.removeLast();
            }
            if (params.continuation == ChatRequest.Continuation.AUTO && !request.getMessages().isEmpty()) {
                Message last = params.continueMsg;
                params.continuation = !last.reasoningContent().isEmpty() && last.content().isEmpty() && last.contentParts().isEmpty()
                        ? ChatRequest.Continuation.REASONING : ChatRequest.Continuation.CONTENT;
            }
        }
        
        List<Object> json = params.messages;
        if (!source.contains("<|channel|>")) {
            // GPT-OSS is the only template that knows the developer role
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
        
        Map<String, Object> extra = new LinkedHashMap<>();
        extra.put("datetime", DateTimeFormatter.ofPattern("MMM dd yyyy", Locale.US).format(params.now));
        extra.put("date_string", DateTimeFormatter.ofPattern("dd MMM yyyy", Locale.US).format(params.now));
        // llama.cpp takes these two from chat_template_kwargs
        if (request.getPreserveReasoning() != null) extra.put("preserve_reasoning", request.getPreserveReasoning());
        if (request.getReasoningEffort() != null && !request.getReasoningEffort().isEmpty()) extra.put("reasoning_effort", request.getReasoningEffort());
        extra.putAll(request.getTemplateArguments());
        params.extraContext = extra;
        
        if (request.getJsonSchema() != null) params.jsonSchema = Json.parse(request.getJsonSchema());
        params.parallelToolCalls = request.isParallelToolCalls();
        
        if (params.addGenerationPrompt && request.isPromptHints() && hasTools) applyPromptHint(params.toolChoice, json);
        
        ChatPrompt prompt;
        if (variant.dialect != null) {
            prompt = variant.dialect.init(renderer(variant), params).toPrompt();
        } else {
            prompt = generate(variant, params, analysis(variant));
        }
        if (request.getContinuation() != ChatRequest.Continuation.NONE && !request.getMessages().isEmpty()) {
            prompt = markContinuation(prompt, request.getMessages().getLast());
        }
        return prompt;
    }
    
    /** The main template's analysis, for tests */
    AutoParser analysis() {
        return analysis(main);
    }
    
    /** The template's analysis, which runs once */
    private AutoParser analysis(Variant variant) {
        Object analysis = variant.analysis;
        if (analysis == null) {
            synchronized (variant) {
                analysis = variant.analysis;
                if (analysis == null) {
                    try {
                        analysis = AutoParser.analyze(variant.template.getSource(), variant.caps, (messages, tools, addGenerationPrompt, enableThinking) -> {
                            GenerationParams p = new GenerationParams();
                            p.messages = messages;
                            p.tools = tools;
                            p.addGenerationPrompt = addGenerationPrompt;
                            p.enableThinking = enableThinking;
                            p.now = ZonedDateTime.now();
                            p.extraContext = new LinkedHashMap<>(Map.of("enable_thinking", enableThinking));
                            try {
                                return join(directApply(variant, p, null));
                            } catch (RuntimeException e) {
                                return null;
                            }
                        });
                    } catch (RuntimeException e) {
                        analysis = e;
                    }
                    variant.analysis = analysis;
                }
            }
        }
        if (analysis instanceof RuntimeException e) {
            throw new IllegalArgumentException("Unable to generate parser for this template. Automatic parser generation failed: " + e.getMessage(), e);
        }
        return (AutoParser) analysis;
    }
    
    /** A port of llama.cpp's peg_generator::generate_parser */
    private ChatPrompt generate(Variant variant, GenerationParams params, AutoParser a) {
        List<Template.Part> parts = new ArrayList<>(directApply(variant, params, null));
        String generationPrompt = generationPrompt(variant, params);
        String parserGenerationPrompt = generationPrompt;
        if (params.hasContinuation()) {
            Message msg = params.continueMsg;
            if (!a.reasoningStart.isEmpty()) {
                int at = generationPrompt.indexOf(a.reasoningStart);
                if (at >= 0) generationPrompt = generationPrompt.substring(0, at);
                generationPrompt += a.reasoningStart + msg.reasoningContent();
                if (params.continuation == ChatRequest.Continuation.CONTENT) generationPrompt += a.reasoningEnd;
            }
            if (params.continuation == ChatRequest.Continuation.CONTENT) generationPrompt += msg.renderContent("\n\n");
            append(parts, generationPrompt, false);
        }
        
        AutoParser.BuildInputs inputs = new AutoParser.BuildInputs(params.tools, params.toolChoice, params.jsonSchema, params.parallelToolCalls,
                params.extractReasoning);
        PegArena parser = a.buildParser(inputs, parserGenerationPrompt);
        
        boolean hasTools = a.toolMode != AutoParser.ToolFormat.NONE && inputs.hasTools();
        String triggerMarker = !a.sectionStart.isEmpty() ? a.sectionStart : a.perCallStart;
        String triggerPattern = a.triggerPattern();
        boolean hasResponseFormat = inputs.hasResponseFormat();
        boolean includeGrammar = hasResponseFormat || (hasTools
                && ((params.toolChoice.isAuto() && (!triggerMarker.isEmpty() || !triggerPattern.isEmpty())) || params.toolChoice.isRequired()));
        String grammar = "";
        boolean lazy = false;
        List<GrammarTrigger> triggers = new ArrayList<>();
        if (includeGrammar) {
            lazy = !hasResponseFormat && params.toolChoice.isAuto();
            boolean isLazy = lazy;
            grammar = JsonSchemaGrammar.build(builder -> parser.buildGrammar(builder, isLazy));
            if (lazy) {
                triggers.add(!triggerMarker.isEmpty() ? GrammarTrigger.word(triggerMarker) : GrammarTrigger.pattern(triggerPattern));
                if (a.openaiWrapperTrigger) triggers.add(GrammarTrigger.word("{\"type\": \"function\","));
            }
        }
        
        String thinkingStart = "";
        List<String> thinkingEnds = new ArrayList<>();
        if (a.reasoningMode != AutoParser.ReasoningMode.NONE) {
            thinkingStart = AutoParser.trim(a.reasoningStart);
            String end = AutoParser.trim(a.reasoningEnd);
            if (!end.isEmpty()) thinkingEnds.add(end);
        }
        return new ChatPrompt(parts, generationPrompt, parser, grammar, lazy, triggers, a.preservedTokens, a.additionalStops, thinkingStart, thinkingEnds);
    }
    
    /** Add text to the prompt, in the last part when it has the same source */
    private static void append(List<Template.Part> parts, String text, boolean input) {
        if (text.isEmpty()) return;
        if (!parts.isEmpty() && parts.getLast().fromInput() == input && !parts.getLast().media()) {
            Template.Part last = parts.getLast();
            parts.set(parts.size() - 1, new Template.Part(last.text() + text, input, false));
        } else {
            parts.add(new Template.Part(text, input, false));
        }
    }
    
    /** The continued message's reasoning and content, which the prompt ends with, come from the messages: mark them so */
    private static ChatPrompt markContinuation(ChatPrompt prompt, Message msg) {
        String generationPrompt = prompt.generationPrompt();
        List<Template.Part> parts = new ArrayList<>(prompt.parts());
        if (parts.isEmpty() || generationPrompt.isEmpty()) return prompt;
        Template.Part last = parts.getLast();
        if (last.fromInput() || last.media() || !last.text().endsWith(generationPrompt)) return prompt;
        // the spans from the end: [template] reasoning [template] content [template]
        List<int[]> spans = new ArrayList<>();
        int end = generationPrompt.length();
        for (String text : new String[] {msg.renderContent("\n\n"), msg.reasoningContent()}) {
            if (text.isEmpty() || end < text.length()) continue;
            int pos = generationPrompt.lastIndexOf(text, end - text.length());
            if (pos >= 0) {
                spans.addFirst(new int[] {pos, text.length()});
                end = pos;
            }
        }
        if (spans.isEmpty()) return prompt;
        String kept = last.text().substring(0, last.text().length() - generationPrompt.length());
        if (kept.isEmpty()) parts.removeLast();
        else parts.set(parts.size() - 1, new Template.Part(kept, false, false));
        int start = 0;
        for (int[] s : spans) {
            append(parts, generationPrompt.substring(start, s[0]), false);
            append(parts, generationPrompt.substring(s[0], s[0] + s[1]), true);
            start = s[0] + s[1];
        }
        append(parts, generationPrompt.substring(start), false);
        return prompt.withParts(parts);
    }
    
    /** Tell the model the tool choice at the end of the last user message */
    private static void applyPromptHint(ToolChoice choice, List<Object> messages) {
        String hint = choice.promptHint();
        if (hint.isEmpty()) return;
        Map<String, Object> lastUser = null;
        for (int i = messages.size() - 1; i >= 0; i--) {
            Map<String, Object> m = map(messages.get(i));
            if ("user".equals(m.get("role"))) {
                lastUser = m;
                break;
            }
        }
        if (lastUser == null) return;
        Object content = lastUser.get("content");
        if (content instanceof List<?> list) {
            @SuppressWarnings("unchecked")
            List<Object> parts = (List<Object>) list;
            if (parts.isEmpty() || !"text".equals(map(parts.getLast()).get("type"))) {
                Map<String, Object> part = new LinkedHashMap<>();
                part.put("type", "text");
                part.put("text", hint);
                parts.add(part);
                return;
            }
            Map<String, Object> part = map(parts.getLast());
            String text = text(part.get("text"));
            part.put("text", text.isEmpty() ? hint : text + "\n\n" + hint);
        } else if (content instanceof String text) {
            lastUser.put("content", text.isEmpty() ? hint : text + "\n\n" + hint);
        }
    }
    
    private Dialect.Renderer renderer(Variant variant) {
        return new Dialect.Renderer() {
            @Override
            public String source() {
                return variant.template.getSource();
            }
            
            @Override
            public List<Template.Part> apply(GenerationParams inputs, List<Object> messages, List<Object> tools, Map<String, Object> extra) {
                return directApply(variant, inputs, messages, tools, extra);
            }
            
            @Override
            public String generationPrompt(GenerationParams inputs, List<Object> messages, List<Object> tools, Map<String, Object> extra) {
                return ChatTemplate.this.generationPrompt(variant, inputs, messages, tools, extra);
            }
        };
    }
    
    /** The text that the template adds to start the answer */
    private String generationPrompt(Variant variant, GenerationParams in) {
        return generationPrompt(variant, in, null, null, null);
    }
    
    private String generationPrompt(Variant variant, GenerationParams in, List<Object> messages, List<Object> tools, Map<String, Object> extra) {
        GenerationParams params = in.copy();
        params.addGenerationPrompt = false;
        params.continuation = ChatRequest.Continuation.NONE;
        String without = join(directApply(variant, params, messages, tools, extra));
        params.addGenerationPrompt = true;
        String with = join(directApply(variant, params, messages, tools, extra));
        int prefix = 0;
        int min = Math.min(with.length(), without.length());
        while (prefix < min && with.charAt(prefix) == without.charAt(prefix)) prefix++;
        return with.substring(prefix);
    }
    
    /** Render the template, as llama.cpp's common_chat_template_direct_apply_impl */
    private List<Template.Part> directApply(Variant variant, GenerationParams params, List<Object> messagesOverride) {
        return directApply(variant, params, messagesOverride, null, null);
    }
    
    private List<Template.Part> directApply(Variant variant, GenerationParams params, List<Object> messagesOverride, List<Object> toolsOverride,
                                            Map<String, Object> additionalContext) {
        Map<String, Object> inputs = new LinkedHashMap<>();
        inputs.put("messages", messagesOverride != null ? messagesOverride : normalize(variant.caps, params.messages));
        inputs.put("bos_token", bosToken);
        inputs.put("eos_token", eosToken);
        inputs.put("enable_thinking", params.enableThinking);
        if (toolsOverride != null) inputs.put("tools", toolsOverride);
        else if (params.tools != null && !params.tools.isEmpty()) inputs.put("tools", params.tools);
        inputs.putAll(params.extraContext);
        if (additionalContext != null) inputs.putAll(additionalContext);
        if (params.addGenerationPrompt) inputs.put("add_generation_prompt", true);
        
        Template.Variables vars = new Template.Variables();
        if (inputs.get("preserve_reasoning") instanceof Boolean enabled) {
            vars.trusted("preserve_thinking", enabled).trusted("clear_thinking", !enabled)
                    .trusted("truncate_history_thinking", !enabled).trusted("drop_thinking", !enabled);
        }
        if (inputs.get("reasoning_effort") instanceof String effort && !effort.isEmpty()) {
            vars.trusted("reasoning_effort", effort).trusted("reasoning_strength", effort);
        }
        inputs.forEach((k, v) -> vars.input(k, copy(v)));
        if (!params.mediaMarkers.isEmpty()) vars.markMedia("messages", params.mediaMarkers);
        vars.trusted("bos_token", bosToken).trusted("eos_token", eosToken);
        
        List<Template.Part> parts = new ArrayList<>(variant.template.renderParts(vars, params.now != null ? params.now : ZonedDateTime.now()));
        if (params.addBos && !parts.isEmpty() && !bosToken.isEmpty()) {
            Template.Part first = parts.getFirst();
            if (!first.fromInput() && first.text().startsWith(bosToken)) {
                parts.set(0, new Template.Part(first.text().substring(bosToken.length()), false, false));
            }
        }
        if (params.addEos && !parts.isEmpty() && !eosToken.isEmpty()) {
            Template.Part last = parts.getLast();
            if (!last.fromInput() && last.text().endsWith(eosToken)) {
                parts.set(parts.size() - 1, new Template.Part(last.text().substring(0, last.text().length() - eosToken.length()), false, false));
            }
        }
        // llama.cpp keeps empty parts from the messages, and so the split between them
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
