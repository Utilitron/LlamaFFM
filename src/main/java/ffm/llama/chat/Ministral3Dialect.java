package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Ministral 3 and Magistral/Mistral Large 3 (common/parsers/ministral3.cpp) */
final class Ministral3Dialect extends Dialect {
    
    @Override
    String name() {
        return "Ministral/Magistral Large 3";
    }
    
    private static Map<String, Object> block(String type, String key, Object value) {
        Map<String, Object> block = new LinkedHashMap<>();
        block.put("type", type);
        block.put(key, value);
        return block;
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        // system and assistant messages as content blocks; the system message may hold thinking too
        List<Object> adjusted = new ArrayList<>();
        for (Object m : inputs.messages) {
            Map<String, Object> msg = map(m);
            String role = string(msg.get("role"));
            if (!role.equals("system") && !role.equals("assistant")) {
                adjusted.add(m);
                continue;
            }
            List<Object> content = new ArrayList<>();
            if (msg.get("reasoning_content") instanceof String reasoning) content.add(block("thinking", "thinking", reasoning));
            if (msg.containsKey("content")) {
                if (msg.get("content") instanceof String text) content.add(block("text", "text", text));
                else if (msg.get("content") instanceof List<?> blocks) content.addAll(blocks);
            }
            Map<String, Object> copy = new LinkedHashMap<>(msg);
            copy.put("content", content);
            copy.remove("reasoning_content");
            adjusted.add(copy);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        
        data.supportsThinking = true;
        data.thinkingStartTag = "[THINK]";
        data.thinkingEndTags = new ArrayList<>(List.of("[/THINK]", "[TOOL_CALLS]"));
        data.prompt = new ArrayList<>(tmpl.apply(inputs, adjusted));
        data.generationPrompt = tmpl.generationPrompt(inputs, adjusted);
        data.preservedTokens = new ArrayList<>(List.of("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "[THINK]" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += "[/THINK]" + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        data.parser = build(p -> {
            Parser generationPrompt = p.eps();
            Parser reasoning = extractReasoning
                    ? p.optional(p.literal("[THINK]").plus(p.reasoning(p.untilOneOf(List.of("[/THINK]", "[TOOL_CALLS]"))))
                            .plus(p.choice(p.literal("[/THINK]"), p.peek(p.literal("[TOOL_CALLS]")))))
                    : p.eps();
            if (hasResponseFormat) {
                // Ministral writes JSON in code fences
                return generationPrompt.plus(reasoning.then("```json").then(p.content(p.schema(p.json(), "response-format", inputs.jsonSchema, false))).then("```"));
            }
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.toolOpen(p.toolName(p.literal(name)).plus(p.literal("[ARGS]")))
                            .plus(p.toolArgs(p.schema(p.json(), "tool-" + toolIndex + "-schema", ChatPegBuilder.toolParameters(function), false)))));
                });
                int minCalls = inputs.toolChoice.isRequired() ? 1 : 0;
                int maxCalls = inputs.parallelToolCalls ? -1 : 1;
                Parser toolCalls = p.triggerRule("tool-call", p.repeat(p.literal("[TOOL_CALLS]").plus(toolChoice[0]), minCalls, maxCalls));
                return generationPrompt.plus(reasoning.then(p.content(p.until("[TOOL_CALLS]"))).then(toolCalls));
            }
            return generationPrompt.plus(reasoning.then(p.content(p.rest())));
        });
        
        if (includeGrammar) {
            data.grammarLazy = !hasResponseFormat && hasTools && inputs.toolChoice.isAuto();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word("[TOOL_CALLS]"));
        }
        return data;
    }
}
