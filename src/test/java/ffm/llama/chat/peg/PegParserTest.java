package ffm.llama.chat.peg;

import ffm.llama.grammar.JsonSchemaGrammar;
import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.*;

import static ffm.llama.chat.peg.ChatPegBuilderTest.*;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Compares the parser engine with llama.cpp's. Each case describes a parser in a small JSON language that a C++
 * program reads too: both give the grammar and, for every prefix of each input, the result, the tree and the message.
 * The cases follow llama.cpp's {@code tests/peg-parser}. See {@code src/test/resources/peg/README.md}.
 */
class PegParserTest {
    
    /** Builds a parser from its JSON description */
    record Interpreter(ChatPegBuilder p) {
        
        List<Parser> all(List<Object> e, int from) {
            List<Parser> out = new ArrayList<>();
            for (int i = from; i < e.size(); i++) out.add(build(e.get(i)));
            return out;
        }
        
        Parser build(Object expr) {
            List<Object> e = list(expr);
            String op = (String) e.get(0);
            java.util.function.IntFunction<String> s = i -> (String) e.get(i);
            java.util.function.IntFunction<Integer> n = i -> ((Number) e.get(i)).intValue();
            java.util.function.IntFunction<Parser> b = i -> build(e.get(i));
            return switch (op) {
                case "eps" -> p.eps();
                case "start" -> p.start();
                case "end" -> p.end();
                case "lit" -> p.literal(s.apply(1));
                case "tok" -> p.token(s.apply(1));
                case "toks" -> p.token(list(e.get(1)).stream().map(String.class::cast).toList(), (Boolean) e.get(2));
                case "seq" -> p.sequence(all(e, 1));
                case "choice" -> p.choice(all(e, 1));
                case "rep" -> p.repeat(b.apply(1), n.apply(2), n.apply(3));
                case "opt" -> p.optional(b.apply(1));
                case "star" -> p.zeroOrMore(b.apply(1));
                case "plus1" -> p.oneOrMore(b.apply(1));
                case "peek" -> p.peek(b.apply(1));
                case "not" -> p.negate(b.apply(1));
                case "any" -> p.any();
                case "space" -> p.space();
                case "chars" -> p.chars(s.apply(1), n.apply(2), n.apply(3));
                case "str" -> p.stringContent(s.apply(1).charAt(0));
                case "until" -> p.until(s.apply(1));
                case "until_one_of" -> p.untilOneOf(list(e.get(1)).stream().map(String.class::cast).toList());
                case "until_p" -> p.until(b.apply(1));
                case "rest" -> p.rest();
                case "through" -> {
                    Parser content = b.apply(1);
                    List<PegBuilder.ThroughBranch> branches = new ArrayList<>();
                    for (Object branch : list(e.get(2))) {
                        Parser delimiter = build(list(branch).get(0));
                        Object rest = list(branch).get(1);
                        branches.add(new PegBuilder.ThroughBranch(delimiter, rest == Json.NULL ? null : build(rest)));
                    }
                    yield p.through(content, branches, (Boolean) e.get(3));
                }
                case "rule" -> p.rule(s.apply(1), b.apply(2), e.size() > 3 && (Boolean) e.get(3));
                case "rule_fn" -> p.rule(s.apply(1), () -> build(e.get(2)), e.size() > 3 && (Boolean) e.get(3));
                case "ref" -> p.ref(s.apply(1));
                case "trigger" -> {
                    Parser start = b.apply(2);
                    yield p.triggerRule(s.apply(1), start, b.apply(3));
                }
                case "atomic" -> p.atomic(b.apply(1));
                case "tag" -> p.tag(s.apply(1), b.apply(2));
                case "gbnf" -> p.gbnf(b.apply(1), s.apply(2));
                case "schema" -> p.schema(b.apply(1), s.apply(2), e.get(3), (Boolean) e.get(4));
                case "json" -> p.json();
                case "python_value" -> p.pythonValue();
                case "marker" -> p.marker();
                case "quoted" -> p.quotedString();
                case "json_member" -> p.jsonMember(s.apply(1), b.apply(2));
                case "safe" -> p.tagWithSafeContent(s.apply(1), s.apply(2), b.apply(3));
                case "permute" -> p.permute(s.apply(1), all(list(e.get(2)), 0));
                case "prefix" -> p.prefix(s.apply(1), s.apply(2));
                case "optspace" -> p.optspace(s.apply(1));
                case "reasoning" -> p.reasoning(b.apply(1));
                case "content" -> p.content(b.apply(1));
                case "tool" -> p.tool(b.apply(1));
                case "tool_open" -> p.toolOpen(b.apply(1));
                case "tool_close" -> p.toolClose(b.apply(1));
                case "tool_id" -> p.toolId(b.apply(1));
                case "tool_name" -> p.toolName(b.apply(1));
                case "tool_args" -> p.toolArgs(b.apply(1));
                case "tool_arg" -> p.toolArg(b.apply(1));
                case "tool_arg_open" -> p.toolArgOpen(b.apply(1));
                case "tool_arg_close" -> p.toolArgClose(b.apply(1));
                case "tool_arg_name" -> p.toolArgName(b.apply(1));
                case "tool_arg_value" -> p.toolArgValue(b.apply(1));
                case "tool_arg_string_value" -> p.toolArgStringValue(b.apply(1));
                default -> throw new IllegalArgumentException("unknown op " + op);
            };
        }
    }
    
    @TestFactory
    List<DynamicTest> shouldMatchLlamaCpp() throws IOException {
        List<Object> cases = list(resource("parser-cases.json"));
        List<Object> expected = list(resource("parser-expected.json"));
        List<DynamicTest> tests = new ArrayList<>();
        for (int i = 0; i < cases.size(); i++) {
            Map<String, Object> c = map(cases.get(i));
            Map<String, Object> e = map(expected.get(i));
            tests.add(DynamicTest.dynamicTest(i + " " + Json.write(c.get("parser")), () -> check(c, e)));
        }
        return tests;
    }
    
    private static void check(Map<String, Object> c, Map<String, Object> e) {
        Map<String, Integer> ids = new HashMap<>();
        if (c.containsKey("tokens")) map(c.get("tokens")).forEach((k, v) -> ids.put(k, ((Number) v).intValue()));
        ChatPegBuilder p = new ChatPegBuilder(PegTokens.of(ids));
        PegArena arena;
        try {
            p.setRoot(new Interpreter(p).build(c.get("parser")));
            arena = p.build();
        } catch (RuntimeException ex) {
            assertEquals(e.get("error"), ex.getMessage(), "building");
            return;
        }
        assertNull(e.get("error"), "building should fail");
        grammar(e, "grammar", () -> JsonSchemaGrammar.build(b -> arena.buildGrammar(b, false)));
        grammar(e, "lazy", () -> JsonSchemaGrammar.build(b -> arena.buildGrammar(b, true)));
        
        Iterator<Object> parses = list(e.get("parses")).iterator();
        boolean allPrefixes = !Boolean.FALSE.equals(c.get("prefixes"));
        for (Object t : list(c.get("inputs"))) {
            ByteArrayOutputStream text = new ByteArrayOutputStream();
            List<Integer> tokens = new ArrayList<>();
            if (t instanceof String s) {
                byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
                text.writeBytes(bytes);
                for (byte ignored : bytes) tokens.add(-1);
            } else {
                for (Object piece : list(t)) {
                    byte[] bytes = ((String) list(piece).get(0)).getBytes(StandardCharsets.UTF_8);
                    if (bytes.length == 0) continue;
                    text.writeBytes(bytes);
                    tokens.add(((Number) list(piece).get(1)).intValue());
                    for (int i = 1; i < bytes.length; i++) tokens.add(-1);
                }
            }
            byte[] all = text.toByteArray();
            for (int n = allPrefixes ? 0 : all.length; n <= all.length; n++) {
                boolean partial = n < all.length;
                for (int strict = 0; strict < 2; strict++) {
                    int flags = strict == 1 ? 0 : ParseContext.LENIENT | (partial ? 0 : ParseContext.COMPLETE);
                    int[] map = tokens.subList(0, n).stream().mapToInt(Integer::intValue).toArray();
                    ParseContext ctx = new ParseContext(Arrays.copyOf(all, n), map, flags);
                    Map<String, Object> want = map(parses.next());
                    String where = "prefix " + n + " of " + Json.write(t) + (strict == 1 ? ", strict" : "");
                    ParseResult result;
                    try {
                        result = arena.parse(ctx);
                    } catch (RuntimeException ex) {
                        assertEquals(want.get("error"), ex.getMessage(), where);
                        continue;
                    }
                    assertNull(want.get("error"), where + " should fail");
                    assertEquals(want.get("type"), result.type().name().toLowerCase(Locale.ROOT), where);
                    assertEquals(((Number) want.get("end")).intValue(), result.end(), where);
                    List<List<Object>> nodes = new ArrayList<>();
                    ctx.ast().visit(result, node -> nodes.add(List.of(node.rule(), node.tag(), (long) node.start(), (long) node.end(),
                            node.partial(), node.text())));
                    assertEquals(want.get("nodes"), nodes, where);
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
        assertFalse(parses.hasNext(), "parses left over");
    }
    
    private static void grammar(Map<String, Object> e, String key, java.util.function.Supplier<String> build) {
        String actual;
        try {
            actual = build.get();
        } catch (RuntimeException ex) {
            assertEquals(e.get(key + "_error"), ex.getMessage(), key);
            return;
        }
        assertNull(e.get(key + "_error"), key + " should fail");
        assertEquals(canonical((String) e.get(key)), canonical(actual), key);
    }
}
