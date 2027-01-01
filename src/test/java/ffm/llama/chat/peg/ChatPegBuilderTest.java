package ffm.llama.chat.peg;

import ffm.llama.chat.ToolChoice;
import ffm.llama.grammar.JsonSchemaGrammar;
import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Compares the shared tool call parsers with llama.cpp's: the same grammars, and the same message from every prefix
 * of each model output. The expected results come from llama.cpp b13741, see {@code src/test/resources/peg/README.md}.
 */
class ChatPegBuilderTest {
    
    static Object resource(String name) throws IOException {
        try (InputStream in = ChatPegBuilderTest.class.getResourceAsStream("/peg/" + name)) {
            assertNotNull(in, name);
            return Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8));
        }
    }
    
    @SuppressWarnings("unchecked")
    static Map<String, Object> map(Object o) {
        return (Map<String, Object>) o;
    }
    
    @SuppressWarnings("unchecked")
    static List<Object> list(Object o) {
        return o == null ? List.of() : (List<Object>) o;
    }
    
    static String string(Map<String, Object> c, String key, String fallback) {
        return c.containsKey(key) ? (String) c.get(key) : fallback;
    }
    
    static boolean flag(Map<String, Object> c, String key) {
        return Boolean.TRUE.equals(c.get(key));
    }
    
    static PegArena build(Map<String, Object> c) {
        ChatPegBuilder p = new ChatPegBuilder();
        List<Object> tools = list(c.get("tools"));
        String kind = (String) c.get("kind");
        boolean parallel = flag(c, "parallel");
        boolean force = flag(c, "force");
        Parser calls;
        String start;
        switch (kind) {
            case "json" -> {
                start = string(c, "start", "<tool_call>");
                ChatPegBuilder.JsonToolsOptions options = new ChatPegBuilder.JsonToolsOptions();
                options.nameKey = string(c, "name_key", "");
                options.argsKey = string(c, "args_key", "");
                options.arrayWrapped = flag(c, "array");
                options.functionIsKey = flag(c, "function_is_key");
                options.callIdKey = string(c, "id_key", "");
                options.genCallIdKey = string(c, "gen_id_key", "");
                options.parametersOrder = list(c.get("order")).stream().map(String.class::cast).toList();
                options.acceptOpenaiWrapper = flag(c, "openai");
                options.toolChoice = new ToolChoice(ToolChoice.Mode.AUTO, list(c.get("allowed")).stream().map(String.class::cast).toList());
                calls = p.standardJsonTools(start, string(c, "end", "</tool_call>"), tools, parallel, force, options);
            }
            case "constructed" -> {
                Map<String, String> markers = new HashMap<>();
                if (c.containsKey("markers")) map(c.get("markers")).forEach((k, v) -> markers.put(k, (String) v));
                start = markers.getOrDefault("tool_call_start_marker", "<tool_call>");
                calls = p.standardConstructedTools(markers, tools, parallel, force);
            }
            default -> {
                start = "[";
                calls = p.pythonStyleToolCalls(tools, parallel, flag(c, "json_literals"), flag(c, "undeclared"));
                if (!force) calls = p.optional(calls);
            }
        }
        Parser reasoning = p.optional(p.literal("<think>").plus(p.reasoning(p.until("</think>"))).plus(p.literal("</think>")).plus(p.space()));
        Parser root = reasoning.plus(p.content(p.until(start))).plus(calls).plus(p.space()).plus(p.end());
        p.setRoot(root);
        return p.build();
    }
    
    /**
     * The grammar with its until rules numbered in the order they appear, and its lines sorted. An until rule is named
     * by its parser's id, and C++ leaves open the order in which {@code a + b} makes a and b, so the ids can differ
     */
    static String canonical(String grammar) {
        Map<String, String> names = new HashMap<>();
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("until-\\d+").matcher(grammar);
        StringBuilder out = new StringBuilder();
        while (m.find()) m.appendReplacement(out, names.computeIfAbsent(m.group(), k -> "until-n" + names.size()));
        m.appendTail(out);
        List<String> lines = new ArrayList<>(List.of(out.toString().split("\n")));
        Collections.sort(lines);
        return String.join("\n", lines);
    }
    
    @TestFactory
    List<DynamicTest> shouldMatchLlamaCpp() throws IOException {
        List<Object> cases = list(resource("builder-cases.json"));
        List<Object> expected = list(resource("builder-expected.json"));
        List<DynamicTest> tests = new ArrayList<>();
        for (int i = 0; i < cases.size(); i++) {
            Map<String, Object> c = map(cases.get(i));
            Map<String, Object> e = map(expected.get(i));
            tests.add(DynamicTest.dynamicTest(i + " " + c.get("kind"), () -> check(c, e)));
        }
        return tests;
    }
    
    private static void check(Map<String, Object> c, Map<String, Object> e) {
        PegArena arena = build(c);
        assertEquals(canonical((String) e.get("grammar")), canonical(JsonSchemaGrammar.build(b -> arena.buildGrammar(b, false))), "grammar");
        assertEquals(canonical((String) e.get("lazy")), canonical(JsonSchemaGrammar.build(b -> arena.buildGrammar(b, true))), "lazy grammar");
        Iterator<Object> parses = list(e.get("parses")).iterator();
        for (Object t : list(c.get("texts"))) {
            byte[] text = ((String) t).getBytes(StandardCharsets.UTF_8);
            for (int n = 0; n <= text.length; n++) {
                boolean partial = n < text.length;
                Map<String, Object> want = map(parses.next());
                byte[] input = Arrays.copyOf(text, n);
                ParseContext ctx = new ParseContext(input, new int[0], ParseContext.LENIENT | (partial ? 0 : ParseContext.COMPLETE));
                ParseResult result = arena.parse(ctx);
                String where = "prefix " + n + " of " + t;
                assertEquals(want.get("type"), result.type().name().toLowerCase(Locale.ROOT), where);
                assertEquals(((Number) want.get("end")).intValue(), result.end(), where);
                ChatPegMapper mapper = new ChatPegMapper();
                mapper.fromAst(ctx.ast(), result);
                assertEquals(want.get("content"), mapper.content.toString(), where);
                assertEquals(want.get("reasoning"), mapper.reasoningContent.toString(), where);
                List<List<String>> calls = new ArrayList<>();
                for (ChatPegMapper.ToolCallBuilder call : mapper.toolCalls) calls.add(List.of(call.name, call.arguments, call.id));
                assertEquals(want.get("calls"), calls, where);
            }
        }
    }
}
