package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Kimi K2 Thinking, with tool call ids {@code functions.<name>:<index>} (common/parsers/kimi-k2.cpp):
 * <pre>
 *   &lt;think&gt;{reasoning}&lt;/think&gt;{content}&lt;|tool_calls_section_begin|&gt;
 *   &lt;|tool_call_begin|&gt;functions.&lt;name&gt;:&lt;index&gt;&lt;|tool_call_argument_begin|&gt;{json_args}&lt;|tool_call_end|&gt;
 *   &lt;|tool_calls_section_end|&gt;
 * </pre>
 */
final class KimiK2Dialect extends Dialect {
    
    @Override
    String name() {
        return "Kimi K2 Thinking";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        data.preservedTokens = new ArrayList<>(List.of("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>", "<|tool_call_begin|>",
                "<|tool_call_argument_begin|>", "<|tool_call_end|>", "<think>", "</think>"));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        String sectionBegin = "<|tool_calls_section_begin|>";
        String sectionEnd = "<|tool_calls_section_end|>";
        String callBegin = "<|tool_call_begin|>";
        String argsBegin = "<|tool_call_argument_begin|>";
        String callEnd = "<|tool_call_end|>";
        String thinkStart = "<think>";
        String thinkEnd = "</think>";
        String genPrompt = "<|im_assistant|>assistant<|im_middle|>";
        
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrompt + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser end = p.end();
            // The model may call tools at the end of its reasoning without closing it
            Parser reasoning = extractReasoning
                    ? p.optional(p.literal(thinkStart).plus(p.reasoning(p.untilOneOf(List.of(thinkEnd, "<|tool_calls_section_begin|>", "<|tool_call_begin|>"))))
                            .plus(p.optional(p.literal(thinkEnd))))
                    : p.eps();
            Parser generationPrompt = p.literal(genPrompt);
            
            if (hasResponseFormat) {
                // Close the optional reasoning block before the required JSON answer
                Parser thinking = extractReasoning ? p.optional(p.literal(thinkStart).plus(p.reasoning(p.until(thinkEnd))).plus(p.literal(thinkEnd))) : p.eps();
                Parser answer = p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false));
                return generationPrompt.plus(thinking).plus(p.space()).plus(answer).plus(p.space()).plus(end);
            }
            if (!hasTools || inputs.toolChoice.isNone()) return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(end);
            
            Parser[] toolChoice = {p.choice()};
            foreachFunction(inputs.tools, (toolIndex, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                // the whole call id, functions.<name>:<digits>
                Parser toolId = p.toolId(p.literal("functions.").plus(p.toolName(p.literal(name))).plus(p.literal(":")).plus(p.chars("[0-9]", 1, -1)));
                Parser toolParser = p.tool(p.toolOpen(toolId.plus(p.literal(argsBegin)))
                        .plus(p.toolArgs(p.schema(p.json(), "tool-" + toolIndex + "-schema", ChatPegBuilder.toolParameters(function), false)))
                        .plus(p.toolClose(p.optional(p.literal(callEnd)))));
                toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, toolParser));
            });
            int minCalls = inputs.toolChoice.isRequired() ? 1 : 0;
            int maxCalls = inputs.parallelToolCalls ? -1 : 1;
            Parser toolCalls = p.rule("tool-calls", p.optional(p.literal(sectionBegin))
                    .plus(p.triggerRule("tool-call", p.repeat(p.literal(callBegin).plus(toolChoice[0]), minCalls, maxCalls).plus(p.optional(p.literal(sectionEnd))))));
            Parser contentBeforeTools = p.content(p.untilOneOf(List.of(sectionBegin, callBegin)));
            return generationPrompt.plus(reasoning).plus(contentBeforeTools).plus(toolCalls).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !hasResponseFormat && inputs.toolChoice.isAuto();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word("<|tool_call_begin|>"));
        }
        return data;
    }
}
