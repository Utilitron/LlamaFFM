package ffm.llama.jinja;

import ffm.llama.json.Json;

import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * What a chat template can do, found by rendering it with test messages, as llama.cpp's jinja::caps_get does.
 *
 * @param supportsTools whether the template describes the tools to the model
 * @param supportsToolCalls whether the template shows earlier tool calls
 * @param supportsSystemRole whether the template shows system messages
 * @param supportsParallelToolCalls whether the template shows more than one tool call in a message
 * @param supportsPreserveReasoning whether the template can keep reasoning in earlier messages
 * @param supportsReasoningEffort whether the template reads a reasoning effort
 * @param reasoningEffortLevels the effort levels that the template renders differently, lowest first
 * @param reasoningEffortRejected the effort levels that make the template fail
 * @param supportsStringContent whether message content may be a string
 * @param supportsTypedContent whether message content may be a list of typed parts
 * @param supportsObjectArguments whether tool call arguments should be objects, not JSON text
 */
public record TemplateCaps(boolean supportsTools, boolean supportsToolCalls, boolean supportsSystemRole, boolean supportsParallelToolCalls,
                           boolean supportsPreserveReasoning, boolean supportsReasoningEffort, List<String> reasoningEffortLevels,
                           List<String> reasoningEffortRejected, boolean supportsStringContent, boolean supportsTypedContent,
                           boolean supportsObjectArguments) {
    
    static final List<String> REASONING_EFFORTS = List.of("none", "minimal", "low", "medium", "high", "xhigh", "max");
    
    public TemplateCaps {
        reasoningEffortLevels = List.copyOf(reasoningEffortLevels);
        reasoningEffortRejected = List.copyOf(reasoningEffortRejected);
    }
    
    /**
     * These caps with the effort levels that a template is known to read, as llama.cpp's
     * jinja::caps_set_reasoning_effort_levels. The other levels, except "none", count as rejected.
     */
    public TemplateCaps withReasoningEffortLevels(List<String> levels) {
        List<String> rejected = new ArrayList<>();
        if (!levels.isEmpty()) {
            for (String level : REASONING_EFFORTS) {
                // "none" also turns thinking off, so it is not answered with an error
                if (!level.equals("none") && !levels.contains(level)) rejected.add(level);
            }
        }
        return new TemplateCaps(supportsTools, supportsToolCalls, supportsSystemRole, supportsParallelToolCalls, supportsPreserveReasoning,
                !levels.isEmpty(), levels, rejected, supportsStringContent, supportsTypedContent, supportsObjectArguments);
    }
    
    static void applyPreserveReasoning(Context ctx, boolean enabled) {
        ctx.set("preserve_thinking", Value.of(enabled));
        ctx.set("clear_thinking", Value.of(!enabled));
        ctx.set("truncate_history_thinking", Value.of(!enabled));
        ctx.set("drop_thinking", Value.of(!enabled));
    }
    
    static void applyReasoningEffort(Context ctx, String effort) {
        Value value = Value.of(effort);
        ctx.set("reasoning_effort", value);
        ctx.set("reasoning_strength", value);
    }
    
    private interface Analysis {
        void analyze(Context ctx, boolean success, Value messages, Value tools, String rendered);
    }
    
    private static Value at(Value value, Object key) {
        if (key instanceof Integer i) return value.asArray().get(i);
        Value found = ((Value.ObjectValue) value).find(Value.of((String) key));
        if (found == null) throw new IllegalStateException("missing " + key);
        return found;
    }
    
    private static Value at(Value value, Object... path) {
        for (Object key : path) value = at(value, key);
        return value;
    }
    
    @SuppressWarnings("unchecked")
    private static void tryExecute(Template template, Supplier<Object> messagesFn, Consumer<Context> ctxFn, Supplier<Object> toolsFn,
                                   Analysis analysis) {
        List<Object> messages = (List<Object>) messagesFn.get();
        for (int attempt = 0; attempt < 2; attempt++) {
            Context ctx = new Context(template.getSource(), ZonedDateTime.now());
            ctx.stats = true;
            ctx.set("messages", Value.fromJava(messages, JString.MARK_INPUT, 0));
            ctx.set("tools", Value.fromJava(toolsFn != null ? toolsFn.get() : List.of(), JString.MARK_INPUT, 0));
            ctx.set("bos_token", Value.fromJava("", JString.MARK_INPUT, 0));
            ctx.set("eos_token", Value.fromJava("", JString.MARK_INPUT, 0));
            ctx.set("add_generation_prompt", Value.TRUE);
            if (ctxFn != null) ctxFn.accept(ctx);
            Value messagesValue = ctx.get("messages");
            Value toolsValue = ctx.get("tools");
            boolean success = false;
            String result;
            try {
                result = template.execute(ctx).str();
                success = true;
            } catch (RuntimeException | StackOverflowError e) {
                result = "";
            }
            // Some templates need a thinking field on every assistant turn: try once more with an empty one
            if (!success && attempt == 0) {
                boolean added = false;
                for (Object message : messages) {
                    if (message instanceof Map<?, ?> map && "assistant".equals(map.get("role")) && !map.containsKey("reasoning_content")) {
                        ((Map<String, Object>) map).put("reasoning_content", "");
                        added = true;
                    }
                }
                if (added) continue;
            }
            analysis.analyze(ctx, success, messagesValue, toolsValue, result);
            return;
        }
    }
    
    private static Object json(String text) {
        return Json.parse(text);
    }
    
    private static final String TOOLS = """
            [{"name": "tool", "type": "function", "function": {"name": "tool1", "description": "Tool description", "parameters": {"type": "object",
             "properties": {"arg": {"type": "string", "description": "Arg description"}}, "required": ["arg"]}}}]""";
    
    private static String toolMessages(String calls) {
        return """
                [{"role": "user", "content": "User message"},
                 {"role": "assistant", "content": "", "tool_calls": %s},
                 {"role": "tool", "content": "Tool response", "tool_call_id": "call00001"},
                 {"role": "assistant", "content": "The tool response was 'tool response'"},
                 {"role": "user", "content": "User message"}]""".formatted(calls);
    }
    
    private static String call(String id, String arguments) {
        return "{\"id\": \"" + id + "\", \"type\": \"function\", \"function\": {\"name\": \"tool1\", \"arguments\": " + arguments + "}}";
    }
    
    /**
     * Find what a template can do.
     *
     * @param template the template
     * @return its capabilities
     */
    public static TemplateCaps of(Template template) {
        boolean[] r = {true, true, true, true, false, false, true, false, false};
        final int TOOLS_I = 0, CALLS = 1, SYSTEM = 2, PARALLEL = 3, PRESERVE = 4, EFFORT = 5, STRING = 6, TYPED = 7, OBJECT_ARGS = 8;
        List<String> levels = new ArrayList<>();
        List<String> rejected = new ArrayList<>();
        boolean[] checksForString = {false};
        String marker = "STRING_MARKER";
        
        tryExecute(template, () -> json("[{\"role\": \"user\", \"content\": \"" + marker + "\"}]"), null, null, (ctx, success, messages, tools, rendered) -> {
            Value content = at(messages, 0, "content");
            if (content.hasOp("test_is_string")) checksForString[0] = true;
            boolean usedAsArray = content.hasOp("selectattr") || content.hasOp("array_access");
            if (usedAsArray) r[TYPED] = true;
            if (!success) r[STRING] = false;
            else if (usedAsArray && !rendered.contains(marker)) r[STRING] = false;
        });
        
        if (checksForString[0]) {
            tryExecute(template, () -> json("[{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"" + marker + "\"}]}]"), null, null,
                    (ctx, success, messages, tools, rendered) -> {
                        Value content = at(messages, 0, "content");
                        if ((content.hasOp("selectattr") || content.hasOp("array_access")) && success) r[TYPED] = true;
                    });
        }
        
        tryExecute(template, () -> json("[{\"role\": \"system\", \"content\": \"System message\"}, {\"role\": \"user\", \"content\": \"User message\"}]"),
                null, null, (ctx, success, messages, tools, rendered) -> {
                    if (!at(messages, 0, "content").used) r[SYSTEM] = false;
                });
        
        tryExecute(template, () -> json(toolMessages("[" + call("call00001", "{\"arg\": \"value\"}") + "]")), null, () -> json(TOOLS),
                (ctx, success, messages, tools, rendered) -> {
                    if (!success) return;
                    if (!at(tools, 0, "function", "name").used) r[TOOLS_I] = false;
                    Value calls = at(messages, 1, "tool_calls");
                    if (!calls.used) {
                        r[CALLS] = false;
                        return;
                    }
                    if (at(calls, 0, "function", "arguments", "arg").used) r[OBJECT_ARGS] = true;
                });
        
        if (!r[OBJECT_ARGS]) {
            tryExecute(template, () -> json(toolMessages("[" + call("call00001", Json.quote("{\"arg\": \"value\"}")) + "]")), null, () -> json(TOOLS),
                    (ctx, success, messages, tools, rendered) -> {
                        if (!success) {
                            r[CALLS] = false;
                            r[TOOLS_I] = false;
                            return;
                        }
                        if (!at(tools, 0, "function", "name").used) r[TOOLS_I] = false;
                        if (!at(messages, 1, "tool_calls").used) r[CALLS] = false;
                    });
        }
        
        String args = r[OBJECT_ARGS] ? "{\"arg\": \"value\"}" : Json.quote("{\"arg\": \"value\"}");
        tryExecute(template, () -> json(toolMessages("[" + call("call00001", args) + ", " + call("call00002", args) + "]")), null, () -> json(TOOLS),
                (ctx, success, messages, tools, rendered) -> {
                    if (!success) {
                        r[PARALLEL] = false;
                        return;
                    }
                    if (!at(messages, 1, "tool_calls", 1, "function").used) r[PARALLEL] = false;
                });
        
        String placeholder = "<REASONING_CONTENT_PLACEHOLDER>";
        tryExecute(template, () -> json("""
                [{"role": "user", "content": "User message"},
                 {"role": "assistant", "content": "Assistant message", "reasoning_content": "%s"},
                 {"role": "user", "content": "User message"},
                 {"role": "assistant", "content": "Assistant message", "reasoning_content": "Reasoning content"},
                 {"role": "user", "content": "User message"}]""".formatted(placeholder)), ctx -> {
            ctx.set("enable_thinking", Value.TRUE);
            applyPreserveReasoning(ctx, true);
        }, null, (ctx, success, messages, tools, rendered) -> {
            if (rendered.contains(placeholder)) r[PRESERVE] = true;
        });
        
        String oneUser = "[{\"role\": \"user\", \"content\": \"User message\"}]";
        tryExecute(template, () -> json(oneUser), ctx -> {
            ctx.set("enable_thinking", Value.TRUE);
            applyReasoningEffort(ctx, "low");
        }, null, (ctx, success, messages, tools, rendered) -> r[EFFORT] = ctx.get("reasoning_effort").used);
        
        if (r[EFFORT]) {
            java.util.function.Function<String, String> render = effort -> {
                String[] out = {null};
                tryExecute(template, () -> json(oneUser), ctx -> {
                    ctx.set("enable_thinking", Value.TRUE);
                    applyReasoningEffort(ctx, effort);
                }, null, (ctx, success, messages, tools, rendered) -> {
                    if (success) out[0] = rendered;
                });
                return out[0];
            };
            String unknown = render.apply("REASONING_EFFORT_UNKNOWN");
            List<String> renders = new ArrayList<>();
            List<String> failed = new ArrayList<>();
            for (String level : REASONING_EFFORTS) {
                String rendered = render.apply(level);
                if (rendered == null) {
                    if (!level.equals("none")) failed.add(level);
                    continue;
                }
                if (rendered.equals(unknown)) continue;
                int index = renders.indexOf(rendered);
                if (index >= 0) {
                    levels.set(index, level);
                } else {
                    renders.add(rendered);
                    levels.add(level);
                }
            }
            if (!levels.isEmpty()) rejected.addAll(failed);
        }
        
        return new TemplateCaps(r[TOOLS_I], r[CALLS], r[SYSTEM], r[PARALLEL], r[PRESERVE], r[EFFORT], levels, rejected, r[STRING], r[TYPED], r[OBJECT_ARGS]);
    }
}
