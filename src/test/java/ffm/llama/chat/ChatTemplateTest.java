package ffm.llama.chat;

import ffm.llama.jinja.Template;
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
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ChatTemplateTest {
    
    /** The day llama.cpp rendered the expected prompts, which some templates write */
    private static final ZonedDateTime RENDERED = ZonedDateTime.of(2027, 1, 1, 0, 0, 0, 0, ZoneOffset.UTC);
    
    private static String resource(String name) throws IOException {
        try (InputStream in = ChatTemplateTest.class.getResourceAsStream("/jinja/" + name)) {
            assertNotNull(in, name);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }
    
    @SuppressWarnings("unchecked")
    static ChatRequest request(Map<String, Object> s) {
        ChatRequest.Builder b = ChatRequest.builder().now(RENDERED).addGenerationPrompt((Boolean) s.get("add_generation_prompt"));
        for (Object o : (List<Object>) s.get("messages")) {
            Map<String, Object> m = (Map<String, Object>) o;
            String content = null;
            List<ContentPart> parts = null;
            if (m.get("content") instanceof String text) {
                content = text;
            } else if (m.get("content") instanceof List<?> list) {
                parts = new ArrayList<>();
                for (Object p : list) parts.add(new ContentPart((String) ((Map<?, ?>) p).get("type"), (String) ((Map<?, ?>) p).get("text")));
            }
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
            b.message(new Message((String) m.get("role"), content, parts, (String) m.get("reasoning_content"), calls, (String) m.get("name"),
                    (String) m.get("tool_call_id")));
        }
        if (s.get("tools") instanceof List<?> tools) {
            for (Object t : tools) {
                Map<String, Object> function = (Map<String, Object>) ((Map<String, Object>) t).get("function");
                b.tool(new ChatTool((String) function.get("name"), (String) function.get("description"), Json.write(function.get("parameters"))));
            }
        }
        if (s.get("enable_thinking") instanceof Boolean thinking) b.enableThinking(thinking);
        return b.build();
    }
    
    @TestFactory
    @SuppressWarnings("unchecked")
    List<DynamicTest> shouldRenderPromptsAsLlamaCpp() throws IOException {
        List<Object> requests = (List<Object>) Json.parse(resource("requests.json"));
        List<DynamicTest> tests = new ArrayList<>();
        for (String line : resource("caps.txt").split("\r?\n")) {
            String name = line.substring(0, line.indexOf(".jinja"));
            ChatTemplate template = ChatTemplate.of(resource("templates/" + name + ".jinja"), "<s>", "</s>");
            List<Object> expected = (List<Object>) Json.parse(resource("expected/" + name + ".json"));
            for (int i = 0; i < requests.size(); i++) {
                Map<String, Object> s = (Map<String, Object>) requests.get(i);
                Map<String, Object> e = (Map<String, Object>) expected.get(i);
                tests.add(DynamicTest.dynamicTest(name + " #" + i, () -> {
                    if (e.containsKey("err")) {
                        assertThrows(RuntimeException.class, () -> template.apply(request(s)));
                        return;
                    }
                    ChatPrompt prompt = template.apply(request(s));
                    assertEquals(e.get("ok"), prompt.text());
                    assertEquals(e.get("gen"), prompt.generationPrompt());
                    assertEquals(marks((List<Object>) e.get("parts")), marks(prompt.parts()));
                }));
            }
        }
        return tests;
    }
    
    /** Which text came from the messages, as a list of [from input, length], with neighbors of one kind joined */
    private static List<List<Integer>> marks(List<?> parts) {
        List<List<Integer>> out = new ArrayList<>();
        for (Object p : parts) {
            int input;
            String text;
            if (p instanceof Template.Part part) {
                input = part.fromInput() ? 1 : 0;
                text = part.text();
            } else {
                Map<?, ?> part = (Map<?, ?>) p;
                input = ((Number) part.get("m")).intValue() != 0 ? 1 : 0;
                text = (String) part.get("t");
            }
            if (text.isEmpty()) continue;
            if (!out.isEmpty() && out.getLast().get(0) == input) {
                out.set(out.size() - 1, List.of(input, out.getLast().get(1) + text.length()));
            } else {
                out.add(List.of(input, text.length()));
            }
        }
        return out;
    }
    
    @Test
    void shouldAdaptMessagesToTheTemplate() {
        // No system role: llama.cpp puts the system message in front of the first user message
        ChatTemplate noSystem = ChatTemplate.of("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no') }}{% endif %}"
                + "[{{ m.role }}]{{ m.content }}{% endfor %}", "", "");
        assertFalse(noSystem.getCaps().supportsSystemRole());
        assertEquals("[user]Be brief\nHi", noSystem.apply(ChatRequest.of(List.of(Message.system("Be brief"), Message.user("Hi")))).text());
        
        // Developer messages are system messages, and parts are joined for a template that reads strings
        ChatTemplate plain = ChatTemplate.of(ChatTemplate.CHATML, "", "");
        ChatPrompt prompt = plain.apply(ChatRequest.of(List.of(new Message("developer", "Rules", null, null, null, null, null),
                Message.user(List.of(ContentPart.text("One"), ContentPart.text("Two"))))));
        assertEquals("<|im_start|>system\nRules<|im_end|>\n<|im_start|>user\nOne\nTwo<|im_end|>\n<|im_start|>assistant\n", prompt.text());
        assertEquals("<|im_start|>assistant\n", prompt.generationPrompt());
        
        // A media marker is its own part
        ChatPrompt media = plain.apply(ChatRequest.of(List.of(Message.user(List.of(ContentPart.text("Look"), ContentPart.media("<__media__>"),
                ContentPart.text("What is it?"))))));
        assertTrue(media.text().contains("Look<__media__>What is it?"), media.text());
        assertTrue(media.parts().stream().anyMatch(p -> p.media() && p.text().equals("<__media__>")));
        
        // Object arguments for templates that read them
        ChatTemplate objects = ChatTemplate.of("{% for m in messages %}{% for c in m.tool_calls or [] %}"
                + "{% for k, v in c.function.arguments.items() %}{{ v }}{% endfor %}{% endfor %}{% endfor %}", "", "");
        assertTrue(objects.getCaps().supportsObjectArguments());
        assertEquals("Paris", objects.apply(ChatRequest.builder().addGenerationPrompt(false).message(Message.user("Weather?"))
                .message(Message.assistant("", List.of(new ToolCall("c1", "get_weather", "{\"city\": \"Paris\"}")))).build()).text());
    }
    
    @Test
    void shouldPassOptionsToTheTemplate() {
        ChatTemplate template = ChatTemplate.of("{{ enable_thinking }} {{ reasoning_effort }} {{ preserve_thinking }} {{ mode }} {{ date_string }}", "", "");
        ChatRequest request = ChatRequest.builder().message(Message.user("x")).enableThinking(false).reasoningEffort("high").preserveReasoning(true)
                .templateArgument("mode", "fast").now(RENDERED).build();
        assertEquals("False high True fast 01 Jan 2027", template.apply(request).text());
    }
}
