package ffm.llama.chat;

import ffm.llama.chat.peg.PegTokens;
import ffm.llama.jinja.Template;
import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Compares the analysis, prompts, grammars and parses with llama.cpp's, for llama.cpp's templates that its
 * differential autoparser handles. See src/test/resources/chat/auto/README.md for how the expected data was made.
 */
class AutoParserTest {
    
    private static final ZonedDateTime RENDERED = ZonedDateTime.of(2027, 1, 1, 0, 0, 0, 0, ZoneOffset.UTC);
    
    private static String resource(String name) throws IOException {
        try (InputStream in = AutoParserTest.class.getResourceAsStream("/chat/auto/" + name)) {
            assertNotNull(in, name);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }
    
    @SuppressWarnings("unchecked")
    static ChatRequest request(Map<String, Object> s) {
        ChatRequest.Builder b = ChatRequest.builder().now(RENDERED);
        for (Object o : (List<Object>) s.get("messages")) b.message(message((Map<String, Object>) o));
        if (s.get("tools") instanceof List<?> tools) {
            for (Object t : tools) {
                Map<String, Object> function = (Map<String, Object>) ((Map<String, Object>) t).get("function");
                b.tool(new ChatTool((String) function.get("name"), (String) function.get("description"), Json.write(function.get("parameters"))));
            }
        }
        Object choice = s.get("tool_choice");
        if ("required".equals(choice)) b.toolChoice(ToolChoice.REQUIRED);
        else if ("none".equals(choice)) b.toolChoice(ToolChoice.NONE);
        else if (choice instanceof Map<?, ?> m) b.toolChoice(ToolChoice.function((String) ((Map<?, ?>) m.get("function")).get("name")));
        if (s.get("parallel_tool_calls") instanceof Boolean v) b.parallelToolCalls(v);
        if (s.get("json_schema") != null) b.jsonSchema(Json.write(s.get("json_schema")));
        if (s.get("enable_thinking") instanceof Boolean v) b.enableThinking(v);
        if (s.get("extract_reasoning") instanceof Boolean v) b.extractReasoning(v);
        if (s.get("continuation") instanceof Number n) b.continuation(ChatRequest.Continuation.values()[n.intValue()]);
        return b.build();
    }
    
    @SuppressWarnings("unchecked")
    static Message message(Map<String, Object> m) {
        List<ToolCall> calls = null;
        if (m.get("tool_calls") instanceof List<?> list) {
            calls = new ArrayList<>();
            for (Object c : list) {
                Map<String, Object> call = (Map<String, Object>) c;
                Map<String, Object> function = (Map<String, Object>) call.get("function");
                Object arguments = function.get("arguments");
                calls.add(new ToolCall((String) call.get("id"), (String) function.get("name"), arguments instanceof String a ? a : Json.write(arguments)));
            }
        }
        return new Message((String) m.get("role"), (String) m.get("content"), null, (String) m.get("reasoning_content"), calls, (String) m.get("name"),
                (String) m.get("tool_call_id"));
    }
    
    static Map<String, Object> analysis(AutoParser a) {
        Map<String, Object> o = new LinkedHashMap<>();
        o.put("user_start", a.userStart);
        o.put("assistant_start", a.assistantStart);
        o.put("reasoning_mode", a.reasoningMode.ordinal());
        o.put("reasoning_start", a.reasoningStart);
        o.put("reasoning_end", a.reasoningEnd);
        o.put("content_mode", a.contentMode.ordinal());
        o.put("content_start", a.contentStart);
        o.put("content_end", a.contentEnd);
        o.put("tool_mode", a.toolMode.ordinal());
        o.put("section_start", a.sectionStart);
        o.put("section_end", a.sectionEnd);
        o.put("per_call_start", a.perCallStart);
        o.put("per_call_end", a.perCallEnd);
        o.put("fun_name_is_key", a.funNameIsKey);
        o.put("tools_array_wrapped", a.toolsArrayWrapped);
        o.put("openai_wrapper_trigger", a.openaiWrapperTrigger);
        o.put("function_field", a.functionField);
        o.put("name_field", a.nameField);
        o.put("args_field", a.argsField);
        o.put("id_field", a.idField);
        o.put("gen_id_field", a.genIdField);
        o.put("parameter_order", new ArrayList<Object>(a.parameterOrder));
        o.put("name_prefix", a.namePrefix);
        o.put("name_suffix", a.nameSuffix);
        o.put("args_separator", a.argsSeparator);
        o.put("close", a.functionClose);
        o.put("args_start", a.argsStart);
        o.put("args_end", a.argsEnd);
        o.put("arg_name_prefix", a.argNamePrefix);
        o.put("arg_name_suffix", a.argNameSuffix);
        o.put("arg_value_prefix", a.argValuePrefix);
        o.put("arg_value_suffix", a.argValueSuffix);
        o.put("arg_separator", a.argSeparator);
        o.put("tolerate_intertag_whitespace", a.tolerateIntertagWhitespace);
        o.put("call_id_pos", a.callIdPos.ordinal());
        o.put("call_id_prefix", a.callIdPrefix);
        o.put("call_id_suffix", a.callIdSuffix);
        o.put("preserved_tokens", new ArrayList<Object>(a.preservedTokens));
        o.put("additional_stops", new ArrayList<Object>(a.additionalStops));
        return o;
    }
    
    /** The grammar with its rules sorted, and llama.cpp's numbered until rules named by their first use */
    static String canonical(String grammar) {
        Map<String, String> names = new java.util.HashMap<>();
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("until-\\d+").matcher(grammar);
        StringBuilder out = new StringBuilder();
        while (m.find()) m.appendReplacement(out, names.computeIfAbsent(m.group(), k -> "until-n" + names.size()));
        m.appendTail(out);
        return String.join("\n", new TreeSet<>(List.of(out.toString().split("\n"))));
    }
    
    static List<Object> result(Message m) {
        List<Object> calls = new ArrayList<>();
        for (ToolCall c : m.toolCalls()) calls.add(List.of(c.name(), c.arguments(), c.id() == null ? "" : c.id()));
        return List.of(m.content(), m.reasoningContent(), calls);
    }
    
    static Object parse(ChatPrompt prompt, String output, boolean partial) {
        try {
            return result(prompt.parse(output, partial));
        } catch (IllegalArgumentException e) {
            return "ERR";
        }
    }
    
    @TestFactory
    List<DynamicTest> shouldFindTheSameDialectsAsLlamaCpp() throws IOException {
        List<DynamicTest> tests = new ArrayList<>();
        for (String line : resource("dialects.txt").split("\r?\n")) {
            if (line.isBlank()) continue;
            String[] f = line.split("\t", -1);
            tests.add(DynamicTest.dynamicTest(f[0], () -> {
                ChatTemplate template = ChatTemplate.of(resource("templates/" + f[0] + ".jinja"), "<s>", "</s>");
                assertEquals(f[1].isEmpty() ? null : f[1], template.getDialect(), f[0]);
            }));
        }
        return tests;
    }
    
    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> shouldMatchLlamaCpp() throws IOException {
        Map<String, Object> scenarios = (Map<String, Object>) Json.parse(resource("scenarios.json"));
        List<Object> scen = (List<Object>) scenarios.get("scenarios");
        List<DynamicTest> tests = new ArrayList<>();
        List<String> names = new ArrayList<>();
        for (String name : resource("templates.txt").split("\r?\n")) if (!name.isBlank()) names.add(name);
        // the templates that llama.cpp reads with code of its own
        for (String line : resource("dialects.txt").split("\r?\n")) {
            String[] f = line.split("\t", -1);
            if (f.length == 2 && !f[1].isEmpty()) names.add(f[0]);
        }
        for (String name : names) {
            Map<String, Object> expected = (Map<String, Object>) Json.parse(resource("expected/" + name + ".json"));
            ChatTemplate template = ChatTemplate.of(resource("templates/" + name + ".jinja"), "<s>", "</s>");
            if (expected.containsKey("dialect")) {
                tests.add(DynamicTest.dynamicTest(name + " dialect", () -> assertEquals(expected.get("dialect"), template.getDialect(), name)));
            } else {
                tests.add(DynamicTest.dynamicTest(name + " analysis", () -> assertEquals(Json.write(expected.get("analysis")),
                        Json.write(analysis(template.analysis())), name + " analysis")));
            }
            List<Object> results = (List<Object>) expected.get("results");
            for (int i = 0; i < scen.size(); i++) {
                Map<String, Object> s = (Map<String, Object>) scen.get(i);
                Map<String, Object> e = (Map<String, Object>) results.get(i);
                tests.add(DynamicTest.dynamicTest(name + " " + s.get("name"), () -> {
                    try {
                        check(template, s, e);
                    } catch (AssertionError | RuntimeException x) {
                        throw new AssertionError(name + " " + s.get("name") + ": " + x.getMessage(), x);
                    }
                }));
            }
        }
        return tests;
    }
    
    /** A loaded model brings its special tokens, and llama.cpp's answers must be read the same with them */
    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> shouldReadAnswersWithTheModelsSpecialTokens() throws IOException {
        List<Object> scen = (List<Object>) ((Map<String, Object>) Json.parse(resource("scenarios.json"))).get("scenarios");
        List<DynamicTest> tests = new ArrayList<>();
        TreeSet<String> names = new TreeSet<>();
        for (String name : resource("templates.txt").split("\r?\n")) if (!name.isBlank()) names.add(name);
        for (String line : resource("dialects.txt").split("\r?\n")) {
            String[] f = line.split("\t", -1);
            if (f.length == 2 && !f[1].isEmpty()) names.add(f[0]);
        }
        for (String name : names) {
            tests.add(DynamicTest.dynamicTest(name, () -> {
                String source = resource("templates/" + name + ".jinja");
                Map<String, Integer> ids = new LinkedHashMap<>();
                java.util.regex.Matcher m = java.util.regex.Pattern.compile("</?[^<>\\s{}'\"=]+>|\\[/?[A-Z_]+]").matcher(source);
                while (m.find()) ids.putIfAbsent(m.group(), 1000 + ids.size());
                ChatTemplate template = ChatTemplate.of(source, "<s>", "</s>").withSpecials(PegTokens.of(ids));
                List<Object> results = (List<Object>) ((Map<String, Object>) Json.parse(resource("expected/" + name + ".json"))).get("results");
                for (int i = 0; i < scen.size(); i++) {
                    Map<String, Object> s = (Map<String, Object>) scen.get(i);
                    Map<String, Object> e = (Map<String, Object>) results.get(i);
                    if (e.containsKey("err")) continue;
                    ChatPrompt p = template.apply(request(s));
                    for (Object o : (List<Object>) e.get("parses")) {
                        Map<String, Object> po = (Map<String, Object>) o;
                        if (!po.containsKey("output")) continue;
                        String output = (String) po.get("output");
                        assertEquals(Json.write(po.get("final")), Json.write(parse(p, output, false)), s.get("name") + ": parse of " + output);
                    }
                }
            }));
        }
        return tests;
    }
    
    @SuppressWarnings("unchecked")
    private static void check(ChatTemplate template, Map<String, Object> s, Map<String, Object> e) {
        {
            {
                    if (e.containsKey("err")) {
                        assertThrows(RuntimeException.class, () -> template.apply(request(s)));
                        return;
                    }
                    ChatPrompt p = template.apply(request(s));
                    assertEquals(e.get("prompt"), p.text(), "prompt");
                    List<Object> parts = new ArrayList<>();
                    for (Template.Part part : p.parts()) parts.add(List.of(part.text(), (part.fromInput() ? 1 : 0) | (part.media() ? 2 : 0)));
                    assertEquals(Json.write(e.get("parts")), Json.write(parts), "parts");
                    assertEquals(e.get("gen"), p.generationPrompt(), "generation prompt");
                    assertEquals(canonical((String) e.get("grammar")), canonical(p.grammar()), "grammar");
                    assertEquals(e.get("lazy"), p.grammarLazy(), "lazy");
                    List<Object> triggers = new ArrayList<>();
                    for (GrammarTrigger t : p.grammarTriggers()) triggers.add(List.of(t.type().ordinal(), t.value()));
                    assertEquals(Json.write(e.get("triggers")), Json.write(triggers), "triggers");
                    assertEquals(e.get("preserved"), p.preservedTokens(), "preserved tokens");
                    assertEquals(e.get("stops"), p.additionalStops(), "stops");
                    assertEquals(e.get("thinking_start"), p.thinkingStartTag(), "thinking start");
                    assertEquals(e.get("thinking_ends"), p.thinkingEndTags(), "thinking ends");
                    for (Object o : (List<Object>) e.get("parses")) {
                        Map<String, Object> po = (Map<String, Object>) o;
                        if (!po.containsKey("output")) continue;
                        String output = (String) po.get("output");
                        byte[] bytes = output.getBytes(StandardCharsets.UTF_8);
                        List<Object> steps = (List<Object>) po.get("steps");
                        String last = null;
                        List<Object> actual = new ArrayList<>();
                        for (int n = 0; n <= bytes.length; n++) {
                            if (n < bytes.length && (bytes[n] & 0xC0) == 0x80) continue;
                            String d = Json.write(parse(p, new String(bytes, 0, n, StandardCharsets.UTF_8), n < bytes.length));
                            if (!d.equals(last)) {
                                actual.add(List.of(n, Json.parse(d)));
                                last = d;
                            }
                        }
                        assertEquals(Json.write(steps), Json.write(actual), "parses of " + output);
                        assertEquals(Json.write(po.get("final")), Json.write(parse(p, output, false)), "parse of " + output);
                    }
            }
        }
    }
}
