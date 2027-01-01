package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema.ValueType;
import ffm.llama.jinja.TemplateCaps;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

/**
 * Muse Glimmer and Muse Spark (common/parsers/muse.cpp). The assistant turn is a list of messages:
 * <pre>
 *   &lt;|start|&gt;assistant to=self&lt;|message|&gt;REASONING&lt;|eom|&gt;
 *   &lt;|start|&gt;assistant to=commentary&lt;|message|&gt;CONTENT&lt;|eom|&gt;
 *   &lt;|start|&gt;assistant to=NAME&lt;|message|&gt;&lt;atem:function_calls&gt;...&lt;/atem:function_calls&gt;&lt;|eom|&gt;
 *   &lt;|start|&gt;assistant to=user&lt;|message|&gt;CONTENT&lt;|eom|&gt;
 * </pre>
 */
final class MuseDialect extends Dialect {
    
    private final boolean freeformReasoning;
    
    MuseDialect(String src) {
        freeformReasoning = src.contains("reasoning_strength") && !src.contains("reasoning_effort_map");
    }
    
    @Override
    String name() {
        return "Muse";
    }
    
    @Override
    TemplateCaps adjustCaps(TemplateCaps caps) {
        // Muse Glimmer reads reasoning_strength without checking it; the others define reasoning_effort_map
        return freeformReasoning ? caps.withReasoningEffortLevels(List.of("low", "medium", "high", "xhigh")) : caps;
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = "<|start|>assistant";
        data.supportsThinking = true;
        data.thinkingStartTag = "<|start|>assistant to=self<|message|>";
        data.thinkingEndTags = new ArrayList<>(List.of("<|eom|>"));
        data.preservedTokens = new ArrayList<>(List.of("<|start|>", "<|message|>", "<|eom|>",
                // the ATEM tool call markup of " to=<tool>" turns
                "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "<|start|>assistant to=self<|message|>" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) {
                data.generationPrompt += "<|eom|><|start|>assistant to=user<|message|>" + msg.renderContent("\n\n");
            }
            data.append(data.generationPrompt);
        }
        
        boolean extractReasoning = inputs.extractReasoning;
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        data.parser = build(inputs, p -> {
            Parser startToken = p.token("<|start|>");
            Parser message = p.token("<|message|>");
            Parser eom = p.token("<|eom|>");
            Parser start = p.rule("start", startToken.plus(p.literal("assistant")));
            
            if (!extractReasoning && !includeGrammar) return start.plus(p.content(p.rest()));
            
            if (extractReasoning) p.rule("analysis", p.literal(" to=self").plus(message).plus(p.reasoning(p.until(eom))).plus(eom));
            else p.rule("analysis", p.literal(" to=self").plus(message).plus(p.content(p.until(eom))).plus(eom));
            Parser analysis = p.ref("analysis");
            Parser preamble = p.rule("preamble", p.literal(" to=commentary").plus(message).plus(p.content(p.until(eom))).plus(eom));
            Parser aside = p.rule("aside", analysis.or(preamble));
            Parser recipient = p.optional(p.literal(" to=user"));
            Parser finalMsg = p.rule("final", recipient.plus(message).plus(p.content(p.until(eom))));
            
            if (hasResponseFormat) {
                Parser responseJson = p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false));
                Parser responseFormat = p.rule("response-format", recipient.plus(message)
                        .plus(p.literal("```json").plus(p.space()).plus(responseJson).plus(p.space()).plus(p.literal("```")).or(responseJson)));
                return p.zeroOrMore(start.plus(analysis)).plus(start).plus(responseFormat);
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser argClose = p.toolArgClose(p.literal("</atem:parameter>"));
                Parser stringValue = p.rule("xml-arg-string", p.through(p.toolArgStringValue(p.until("</atem:parameter>")), argClose));
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> argRules = new ArrayList<>();
                    foreachParameter(function, (paramIndex, prop) -> {
                        EnumSet<ValueType> types = prop.schema().valueTypes();
                        Parser valueParser;
                        if (types.equals(EnumSet.of(ValueType.STRING))) {
                            valueParser = stringValue;
                        } else if (types.contains(ValueType.STRING)) {
                            // The string alternative accepts any text, so only the parser needs the JSON alternatives
                            Parser jsonValue = p.choice();
                            if (types.contains(ValueType.OBJECT)) jsonValue = jsonValue.or(p.jsonObject());
                            if (types.contains(ValueType.ARRAY)) jsonValue = jsonValue.or(p.jsonArray());
                            if (types.contains(ValueType.NUMBER) || types.contains(ValueType.INTEGER)) jsonValue = jsonValue.or(p.jsonNumber());
                            if (types.contains(ValueType.BOOLEAN)) jsonValue = jsonValue.or(p.jsonBool());
                            if (types.contains(ValueType.NULL)) jsonValue = jsonValue.or(p.jsonNull());
                            valueParser = p.gbnf(p.atomic(p.toolArgJsonValue(jsonValue).plus(argClose)).or(stringValue), "xml-arg-string");
                        } else {
                            valueParser = p.toolArgJsonValue(p.schema(p.json(), "tool-" + toolIndex + "-arg-" + paramIndex + "-schema", prop.schema()))
                                    .plus(argClose);
                        }
                        argRules.add(p.toolArg(p.toolArgOpen(p.literal("<atem:parameter name=\"").plus(p.toolArgName(p.literal(prop.name())))
                                .plus(p.literal("\">"))).plus(valueParser)));
                    });
                    Parser args = p.eps();
                    if (!argRules.isEmpty()) args = p.zeroOrMore(p.choice(argRules).plus(p.space()));
                    Parser open = p.toolOpen(startToken.plus(p.literal("assistant to=")).plus(p.toolName(p.literal(name))).plus(message));
                    Parser body = p.rule("tool-" + toolIndex, p.literal("<atem:function_calls>").plus(p.space())
                            .plus(p.literal("<atem:invoke name=\"" + name + "\">")).plus(p.space())
                            .then(p.toolArgs(args))
                            .then(p.toolClose(p.literal("</atem:invoke>").plus(p.space()).plus(p.literal("</atem:function_calls>")))));
                    toolChoice[0] = toolChoice[0].or(open.plus(body));
                });
                Parser more = inputs.parallelToolCalls ? p.zeroOrMore(eom.plus(toolChoice[0])) : p.eps();
                Parser toolCalls = p.rule("tool-calls", toolChoice[0].plus(more));
                // Only one analysis channel before a required tool call
                if (inputs.toolChoice.isRequired()) return p.optional(start.plus(analysis)).plus(toolCalls);
                Parser trailingCalls = p.optional(eom.plus(toolCalls));
                return p.zeroOrMore(start.plus(aside)).plus(toolCalls.or(start.plus(finalMsg).plus(trailingCalls)));
            }
            return p.zeroOrMore(start.plus(aside)).plus(start).plus(finalMsg);
        });
        
        if (includeGrammar) {
            // Every message starts with a recipient header, so the grammar is not lazy
            data.grammarLazy = false;
            data.buildGrammar(false);
        }
        return data;
    }
}
