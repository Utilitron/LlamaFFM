package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * MiniCPM5 (common/parsers/minicpm5.cpp): optional {@code <think>} reasoning, and tool calls
 * {@code <function name="foo"><param name="bar">value</param></function>}
 */
final class MiniCpm5Dialect extends Dialect {
    
    @Override
    String name() {
        return "MiniCPM5";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        data.preservedTokens = new ArrayList<>(List.of("<function", "<param", "</function>", "</param>", "<think>", "</think>"));
        data.thinkingStartTag = "<think>";
        data.thinkingEndTags = new ArrayList<>(List.of("</think>"));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "<|im_start|>assistant\n<think>\n" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += "\n</think>\n\n" + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal("<|im_start|>assistant\n");
            Parser reasoning = p.eps();
            if (extractReasoning) reasoning = p.literal("<think>").then(p.reasoning(p.until("</think>"))).then("</think>").plus(p.space());
            
            if (hasResponseFormat) {
                return generationPrompt.plus(reasoning).plus(p.content(p.schema(p.json(), "response-format", inputs.jsonSchema, false)));
            }
            if (hasTools && !inputs.toolChoice.isNone()) {
                // CDATA lets a value hold text that would otherwise close the tag, such as </param>; only the inner
                // text is read, without the CDATA markers
                Parser stringValue = p.choice(
                        p.literal("<![CDATA[").plus(p.through(p.toolArgStringValue(p.until("]]>")), "]]>")).plus(p.toolArgClose(p.literal("</param>"))),
                        p.negate(p.literal("<![CDATA[")).plus(p.through(p.toolArgStringValue(p.until("</param>")), p.toolArgClose(p.literal("</param>")))));
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> argRules = new ArrayList<>();
                    foreachParameter(function, (paramIndex, prop) -> {
                        Parser valueParser = prop.schema().mayBeString() ? stringValue
                                : p.toolArgJsonValue(p.schema(p.json(), "tool-" + toolIndex + "-arg-" + paramIndex + "-schema", prop.schema()))
                                        .plus(p.toolArgClose(p.literal("</param>")));
                        argRules.add(p.toolArg(p.toolArgOpen(p.literal("<param name=\"").plus(p.toolArgName(p.literal(prop.name()))).plus(p.literal("\">")))
                                .plus(valueParser)));
                    });
                    Parser args = p.eps();
                    if (!argRules.isEmpty()) args = p.zeroOrMore(p.choice(argRules).plus(p.space()));
                    Parser toolParser = p.tool(p.toolOpen(p.literal("<function name=\"").plus(p.toolName(p.literal(name))).plus(p.literal("\">")))
                            .then(p.toolArgs(args)).then(p.toolClose(p.literal("</function>"))));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, toolParser));
                });
                int maxCalls = inputs.parallelToolCalls ? -1 : 1;
                Parser toolCalls = p.triggerRule("tool-call", p.repeat(toolChoice[0].plus(p.space()), 1, maxCalls));
                Parser content = p.content(p.until("<function"));
                return generationPrompt.plus(reasoning).plus(content).plus(toolCalls).plus(p.end());
            }
            return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(p.end());
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired()));
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word("<function"));
        }
        return data;
    }
}
