package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema.ValueType;
import ffm.llama.grammar.JsonSchemaGrammar;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

/**
 * Harmony with XML tool calls: {@code <|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|>
 * <rfl:parameter name="KEY">\nVALUE\n</rfl:parameter>} (common/parsers/harmony-xml.cpp)
 */
final class HarmonyXmlDialect extends Dialect {
    
    // The end-of-generation text must reach the parser: an XML call has no closing tag of its own
    private static final List<String> EOG = List.of("<|call|>", "<|return|>", "<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>");
    private static final String PARAM_OPEN = "<rfl:parameter name=\"";
    private static final String PARAM_CLOSE = "\n</rfl:parameter>";
    
    @Override
    String name() {
        return "Harmony XML";
    }
    
    private static List<String> withEog(List<String> delims) {
        List<String> out = new ArrayList<>(delims);
        out.addAll(EOG);
        return out;
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        data.thinkingStartTag = "<|channel|>analysis<|message|>";
        data.thinkingEndTags = new ArrayList<>(List.of("<|end|>"));
        data.preservedTokens = new ArrayList<>(List.of("<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>"));
        data.preservedTokens.addAll(EOG);
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "<|start|>assistant<|channel|>analysis<|message|>" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) {
                data.generationPrompt += "<|end|><|start|>assistant<|channel|>final<|message|>" + msg.renderContent("\n\n");
            }
            data.append(data.generationPrompt);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        boolean extractReasoning = inputs.extractReasoning;
        
        data.parser = build(p -> {
            Parser start = p.rule("start", p.literal("<|start|>assistant"));
            Parser eogChoice = p.choice();
            for (String tok : EOG) eogChoice = eogChoice.or(p.literal(tok));
            Parser eog = eogChoice;
            
            Parser analysisOpen = p.literal("<|channel|>analysis<|message|>");
            Parser analysisBody = p.untilOneOf(withEog(List.of("<|end|>", "<|constrain|><|start|>assistant", "<|start|>assistant")));
            Parser analysisClose = p.optional(p.literal("<|end|>").or(p.literal("<|constrain|>")).or(eog));
            if (extractReasoning) p.rule("analysis", analysisOpen.plus(p.reasoning(analysisBody)).plus(analysisClose));
            else p.rule("analysis", p.atomic(p.content(analysisOpen)).plus(p.content(analysisBody.plus(analysisClose))));
            Parser analysis = p.ref("analysis");
            
            Parser finalMsg = p.rule("final", p.literal("<|channel|>final<|message|>").plus(p.content(p.untilOneOf(withEog(List.of("<|end|>")))))
                    .plus(p.optional(p.literal("<|end|>").or(eog))));
            
            if (hasResponseFormat) {
                Parser constrainType = p.chars("[A-Za-z0-9_-]", 1, -1);
                Parser constraint = p.optional(p.space().plus(p.optional(p.literal("<|constrain|>"))).plus(constrainType));
                Parser responseFormat = p.rule("response-format", p.literal("<|channel|>final").plus(constraint).plus(p.literal("<|message|>"))
                        .plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))).plus(p.optional(p.literal("<|end|>").or(eog))));
                return start.plus(p.zeroOrMore(analysis.plus(start))).plus(responseFormat);
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                // tolerate a missing closing tag
                List<String> valueEnds = withEog(List.of(PARAM_OPEN, "<|end|>"));
                List<String> stringEnds = new ArrayList<>(List.of(PARAM_CLOSE));
                Parser nextOpenChoice = p.choice();
                for (String e : valueEnds) {
                    stringEnds.add("\n" + e);
                    nextOpenChoice = nextOpenChoice.or(p.literal(e));
                }
                Parser nextOpen = nextOpenChoice;
                Parser argClose = p.toolArgClose(p.gbnf(p.literal(PARAM_CLOSE).or(p.literal("\n").plus(p.peek(p.optional(p.literal("\n")).plus(nextOpen)))),
                        JsonSchemaGrammar.formatLiteral("\n") + " " + JsonSchemaGrammar.formatLiteral(PARAM_CLOSE.substring(1)) + "?"));
                Parser stringValue = p.toolArgStringValue(p.untilOneOf(stringEnds));
                Parser argString0 = p.rule("rfl-arg-string", p.through(stringValue, p.toolArgClose(p.literal(PARAM_CLOSE))));
                // the parser also accepts a value with no closing tag, the grammar still requires the closing tag
                Parser missingClose = stringValue.plus(p.toolArgClose(p.literal("\n").plus(p.peek(p.optional(p.literal("\n")).plus(nextOpen)))));
                Parser argString = p.gbnf(argString0.or(missingClose), "rfl-arg-string");
                Parser argSep = p.optional(p.literal("\n"));
                
                StringBuilder callCloseGbnf = new StringBuilder(JsonSchemaGrammar.formatLiteral("<|end|>"));
                for (String tok : EOG) callCloseGbnf.append(" | ").append(JsonSchemaGrammar.formatLiteral(tok));
                Parser callClose = p.gbnf(p.literal("<|end|>").or(eog).or(p.peek(p.literal("<|start|>assistant"))), "(" + callCloseGbnf + ")?");
                
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> argRules = new ArrayList<>();
                    foreachParameter(function, (paramIndex, param) -> {
                        String ruleName = "tool-" + toolIndex + "-arg-" + paramIndex;
                        Parser argOpen = p.toolArgOpen(p.literal(PARAM_OPEN).plus(p.toolArgName(p.literal(param.name()))).plus(p.literal("\">\n")));
                        EnumSet<ValueType> types = param.schema().valueTypes();
                        Parser argValue;
                        if (!types.contains(ValueType.STRING) && (types.contains(ValueType.OBJECT) || types.contains(ValueType.ARRAY))) {
                            // the schema grammar fixes the key order, and the model writes keys in its own order
                            argValue = p.toolArgJsonValue(p.json()).plus(argClose);
                        } else if (!types.contains(ValueType.STRING)) {
                            argValue = p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", param.schema())).plus(argClose);
                        } else if (types.equals(EnumSet.of(ValueType.STRING))) {
                            argValue = argString;
                        } else {
                            // the grammar keeps only the string rule; the parser tries JSON first to type the value
                            Parser jsonValue = p.choice();
                            if (types.contains(ValueType.OBJECT)) jsonValue = jsonValue.or(p.jsonObject());
                            if (types.contains(ValueType.ARRAY)) jsonValue = jsonValue.or(p.jsonArray());
                            if (types.contains(ValueType.NUMBER) || types.contains(ValueType.INTEGER)) jsonValue = jsonValue.or(p.jsonNumber());
                            if (types.contains(ValueType.BOOLEAN)) jsonValue = jsonValue.or(p.jsonBool());
                            if (types.contains(ValueType.NULL)) jsonValue = jsonValue.or(p.jsonNull());
                            argValue = p.gbnf(p.atomic(p.toolArgJsonValue(jsonValue).plus(argClose)).or(argString), "rfl-arg-string");
                        }
                        argRules.add(p.rule(ruleName, p.toolArg(argOpen.plus(argValue))));
                    });
                    if (argRules.isEmpty()) {
                        Parser anyName = p.chars("[^\"\\n<]", 1, -1);
                        argRules.add(p.rule("tool-" + toolIndex + "-arg-any",
                                p.toolArg(p.toolArgOpen(p.literal(PARAM_OPEN).plus(p.toolArgName(anyName)).plus(p.literal("\">\n"))).plus(argString))));
                    }
                    Parser args = p.zeroOrMore(p.choice(argRules).plus(argSep));
                    Parser call = p.tool(p.toolOpen(p.literal(" to=").plus(p.toolName(p.literal(name)))
                                    .plus(p.literal("<|channel|>analysis <|constrain|>xml<|message|>")))
                            .plus(p.toolArgs(args)).plus(p.toolClose(callClose)));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, call));
                });
                Parser toolCalls = inputs.parallelToolCalls ? toolChoice[0].plus(p.zeroOrMore(start.plus(toolChoice[0]))) : toolChoice[0];
                Parser toolCall = p.triggerRule("tool-call", toolCalls);
                if (inputs.toolChoice.isRequired()) return start.plus(p.zeroOrMore(analysis.plus(start))).plus(toolCall);
                return start.plus(p.zeroOrMore(analysis.plus(start))).plus(toolCall.or(finalMsg).or(p.content(p.rest())));
            }
            
            Parser unsolicited = p.rule("unsolicited", p.atomic(p.literal(" to=").plus(p.rest())));
            // output without a channel header is content instead of an error
            return start.plus(p.zeroOrMore(analysis.plus(start))).plus(finalMsg.or(unsolicited).or(p.content(p.rest())));
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired()));
            data.buildGrammar();
            if (data.grammarLazy) {
                data.grammarTriggers.add(GrammarTrigger.pattern("^\\s+to$"));
                data.grammarTriggers.add(GrammarTrigger.pattern("<\\|start\\|>assistant(\\s+to)"));
            }
        }
        return data;
    }
}
