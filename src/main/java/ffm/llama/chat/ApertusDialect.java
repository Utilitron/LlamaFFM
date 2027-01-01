package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Apertus 1.5: reasoning in {@code <|inner_prefix|>…<|inner_suffix|>}, tool calls as
 * {@code <|tools_prefix|>[{"function_name": {...}}]<|tools_suffix|>} (common/parsers/apertus.cpp)
 */
final class ApertusDialect extends Dialect {
    
    private static final String ASSISTANT_START = "<|assistant_start|>";
    private static final String INNER_START = "<|inner_prefix|>";
    private static final String INNER_END = "<|inner_suffix|>";
    private static final String TOOLS_START = "<|tools_prefix|>";
    private static final String TOOLS_END = "<|tools_suffix|>";
    
    @Override
    String name() {
        return "Apertus 1.5";
    }
    
    /** Assistant history as content blocks: the template rejects mixed string and block formats */
    private static List<Object> adjustMessages(List<Object> messages) {
        List<Object> adjusted = new ArrayList<>();
        for (Object m : messages) {
            Map<String, Object> message = map(m);
            if (!"assistant".equals(message.get("role"))) {
                adjusted.add(m);
                continue;
            }
            List<Object> blocks = new ArrayList<>();
            if (message.get("reasoning_content") instanceof String reasoning && !reasoning.isEmpty()) {
                blocks.add(block("thoughts", "text", reasoning));
            }
            if (message.get("content") instanceof String content && !content.isEmpty()) {
                blocks.add(block("response", "text", content));
            }
            if (message.get("tool_calls") instanceof List<?> calls && !calls.isEmpty()) {
                blocks.add(block("tool_calls", "calls", calls));
            }
            Map<String, Object> converted = new LinkedHashMap<>(message);
            Map<String, Object> content = new LinkedHashMap<>();
            content.put("blocks", blocks);
            converted.put("content", content);
            converted.remove("reasoning_content");
            converted.remove("tool_calls");
            adjusted.add(converted);
        }
        return adjusted;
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
        List<Object> adjusted = adjustMessages(inputs.messages);
        data.prompt = new ArrayList<>(tmpl.apply(inputs, adjusted));
        data.generationPrompt = tmpl.generationPrompt(inputs, adjusted);
        data.supportsThinking = true;
        data.thinkingStartTag = INNER_START;
        data.thinkingEndTags = new ArrayList<>(List.of(INNER_END));
        data.preservedTokens = new ArrayList<>(List.of(INNER_START, INNER_END, TOOLS_START, TOOLS_END));
        
        if (inputs.hasContinuation()) {
            Message message = inputs.continueMsg;
            data.generationPrompt = ASSISTANT_START;
            if (!message.reasoningContent().isEmpty()) {
                data.generationPrompt += INNER_START + message.reasoningContent();
                if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += INNER_END;
            }
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += message.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        boolean hasTools = hasTools(inputs.tools) && !inputs.toolChoice.isNone();
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || hasTools;
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal(ASSISTANT_START);
            Parser end = p.end();
            Parser reasoning = p.eps();
            if (extractReasoning) {
                reasoning = p.optional(p.literal(INNER_START).plus(p.reasoning(p.until(INNER_END))).plus(p.literal(INNER_END)));
            }
            if (hasResponseFormat) {
                return generationPrompt.plus(reasoning).plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))).plus(end);
            }
            if (!hasTools) return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(end);
            
            Parser[] toolChoice = {p.choice()};
            foreachFunction(inputs.tools, (index, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                // Do not emit a prefix name before the complete JSON key arrives
                Parser key = p.atomic(p.toolOpen(p.literal("{")).plus(p.space()).plus(p.literal("\"")).plus(p.toolName(p.literal(name)))
                        .plus(p.literal("\"")).plus(p.space()).plus(p.literal(":")));
                toolChoice[0] = toolChoice[0].or(p.rule("tool-" + name, p.tool(key.plus(p.space())
                        .plus(p.toolArgs(p.schema(p.json(), "tool-" + name + "-schema", ffm.llama.chat.peg.ChatPegBuilder.toolParameters(function), false)))
                        .plus(p.space()).plus(p.toolClose(p.literal("}"))))));
            });
            Parser toolCalls = toolChoice[0];
            if (inputs.parallelToolCalls) toolCalls = toolCalls.plus(p.zeroOrMore(p.space().plus(p.literal(",")).plus(p.space()).plus(toolChoice[0])));
            // Allow the EOG token once the tool-call JSON is complete
            Parser suffix = p.optional(p.literal(TOOLS_END));
            Parser toolSection = p.triggerRule("tool-call", p.literal(TOOLS_START).plus(p.space()).plus(p.literal("[")).plus(p.space())
                    .plus(toolCalls).plus(p.space()).plus(p.literal("]")).plus(p.space()).plus(suffix));
            Parser contentBefore = p.content(p.until(TOOLS_START));
            Parser contentAfter = p.content(p.rest());
            Parser tools = inputs.toolChoice.isRequired() ? toolSection : p.optional(toolSection);
            return generationPrompt.plus(reasoning).plus(contentBefore).plus(tools).plus(contentAfter).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || inputs.toolChoice.isRequired());
            data.buildGrammar();
            if (hasTools && data.grammarLazy) data.grammarTriggers.add(GrammarTrigger.word(TOOLS_START));
        }
        return data;
    }
}
