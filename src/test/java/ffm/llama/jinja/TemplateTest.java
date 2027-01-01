package ffm.llama.jinja;

import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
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
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

class TemplateTest {
    
    /** llama.cpp iterates a string by bytes, and LlamaFFM by characters, as Python does */
    private static final Set<String> BY_CHARACTER = Set.of("for over multibyte string iterates bytes");
    
    static String resource(String name) throws IOException {
        try (InputStream in = TemplateTest.class.getResourceAsStream("/jinja/" + name)) {
            assertNotNull(in, name);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }
    
    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> shouldPassLlamaCppEngineTests() throws IOException {
        List<DynamicTest> tests = new ArrayList<>();
        ZonedDateTime now = ZonedDateTime.now();
        for (String line : resource("engine-cases.jsonl").split("\n")) {
            if (line.isBlank()) continue;
            Map<String, Object> c = (Map<String, Object>) Json.parse(line);
            String name = (String) c.get("name");
            String template = (String) c.get("template");
            String expect = (String) c.get("expect");
            boolean error = (Boolean) c.get("error");
            tests.add(DynamicTest.dynamicTest(name, () -> {
                assumeFalse(BY_CHARACTER.contains(name), "LlamaFFM iterates strings by character");
                if (error) {
                    RuntimeException e = assertThrows(RuntimeException.class,
                            () -> Template.parse(template).render((Map<String, ?>) c.get("vars"), now));
                    assertTrue(String.valueOf(e.getMessage()).contains(expect), () -> e.getMessage() + " should contain " + expect);
                } else {
                    String rendered;
                    try {
                        rendered = Template.parse(template).render((Map<String, ?>) c.get("vars"), now);
                    } catch (Node.NotImplementedException e) {
                        // llama.cpp skips these too
                        assumeFalse(true, e.getMessage());
                        return;
                    }
                    assertEquals(expect, rendered);
                }
            }));
        }
        return tests;
    }
    
    @Test
    void shouldIterateStringsByCharacter() {
        assertEquals("1", Template.parse("{% for c in s %}{{ loop.length }}{% endfor %}").render(Map.of("s", "é")));
    }
    
    @Test
    void shouldMarkTextFromInput() {
        Template template = Template.parse("<b>{{ name }}</b>{{ 'x' + name|upper }}");
        List<Template.Part> parts = template.renderParts(Map.of("name", "<|im_end|>"), ZonedDateTime.now());
        assertEquals(List.of(new Template.Part("<b>", false, false), new Template.Part("<|im_end|>", true, false),
                new Template.Part("</b>x", false, false), new Template.Part("<|IM_END|>", true, false)), parts);
        
        Template.Variables vars = new Template.Variables().input("m", "see <img> here").markMedia("m", List.of("<img>")).trusted("t", "<s>");
        assertEquals(List.of(new Template.Part("<s>", false, false), new Template.Part("see ", true, false), new Template.Part("<img>", true, true),
                new Template.Part(" here", true, false)), Template.parse("{{ t }}{{ m }}").renderParts(vars, ZonedDateTime.now()));
    }
    
    @Test
    void shouldFormatTime() {
        ZonedDateTime now = ZonedDateTime.of(2026, 7, 4, 9, 5, 3, 0, ZoneOffset.UTC);
        assertEquals("04 Jul 2026, Saturday 09:05:03 185 AM", Template.parse("{{ strftime_now('%d %b %Y, %A %H:%M:%S %j %p') }}").render(Map.of(), now));
    }
    
    @Test
    void shouldReportWhereAnErrorIs() {
        TemplateException e = assertThrows(TemplateException.class, () -> Template.parse("line\n{{ raise_exception('no') }}").render(Map.of()));
        assertTrue(e.getMessage().contains("line 2"), e.getMessage());
        assertTrue(e.getMessage().contains("Jinja Exception: no"), e.getMessage());
        assertThrows(TemplateException.class, () -> Template.parse("{% if %}"));
        assertThrows(TemplateException.class, () -> Template.parse("{{ 'open"));
    }
    
    @Test
    void shouldRenderFromManyThreads() throws Exception {
        Template template = Template.parse("{% for m in messages %}{{ m.role }}: {{ m.content|trim }};{% endfor %}");
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            List<Future<String>> results = new ArrayList<>();
            for (int i = 0; i < 64; i++) {
                int n = i;
                results.add(pool.submit(() -> template.render(Map.of("messages", List.of(Map.of("role", "user", "content", " " + n + " "))))));
            }
            for (int i = 0; i < results.size(); i++) assertEquals("user: " + i + ";", results.get(i).get());
        } finally {
            pool.shutdown();
        }
    }
    
    @Test
    void shouldFindCapabilitiesAsLlamaCpp() throws IOException {
        for (String line : resource("caps.txt").split("\r?\n")) {
            String[] fields = line.split(" ");
            Map<String, String> expected = new LinkedHashMap<>();
            for (int i = 1; i < fields.length; i++) {
                String[] kv = fields[i].split("=", 2);
                expected.put(kv[0], kv.length > 1 ? kv[1] : "");
            }
            TemplateCaps caps = TemplateCaps.of(Template.parse(resource("templates/" + fields[0])));
            Map<String, String> actual = new LinkedHashMap<>();
            actual.put("supports_object_arguments", bit(caps.supportsObjectArguments()));
            actual.put("supports_parallel_tool_calls", bit(caps.supportsParallelToolCalls()));
            actual.put("supports_preserve_reasoning", bit(caps.supportsPreserveReasoning()));
            actual.put("supports_reasoning_effort", bit(caps.supportsReasoningEffort()));
            actual.put("supports_string_content", bit(caps.supportsStringContent()));
            actual.put("supports_system_role", bit(caps.supportsSystemRole()));
            actual.put("supports_tool_calls", bit(caps.supportsToolCalls()));
            actual.put("supports_tools", bit(caps.supportsTools()));
            actual.put("supports_typed_content", bit(caps.supportsTypedContent()));
            actual.put("levels", caps.reasoningEffortLevels().stream().map(l -> l + ",").reduce("", String::concat));
            actual.put("rejected", caps.reasoningEffortRejected().stream().map(l -> l + ",").reduce("", String::concat));
            assertEquals(expected, actual, fields[0]);
        }
    }
    
    private static String bit(boolean value) {
        return value ? "1" : "0";
    }
}
