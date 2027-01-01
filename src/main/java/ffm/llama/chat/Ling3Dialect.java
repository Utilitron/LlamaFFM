package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema.ValueType;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

/**
 * Ling 3.0 and Bailing V3 (common/parsers/ling3.cpp): {@code <role>X</role>} sections with tagged tool calls,
 * {@code [<think>...</think>] [content] {<tool_call>name <arg_key>k</arg_key>\n<arg_value>v</arg_value>...</tool_call>}}.
 * The generation prompt opens the think block, so reasoning ends at {@code </think>} or at a tool call.
 */
final class Ling3Dialect extends Dialect {
    
    @Override
    String name() {
        return "Ling 3.0 (Bailing V3)";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        
        String role = "<role>ASSISTANT</role>";
        String thinkStart = "<think>";
        String thinkEnd = "</think>";
        String callStart = "<tool_call>";
        String callEnd = "</tool_call>";
        String argKey = "<arg_key>";
        String argKeyEnd = "</arg_key>";
        String argVal = "<arg_value>";
        String roleEnd = "<|role_end|>";
        String argValEnd = "</arg_value>";
        
        data.preservedTokens = new ArrayList<>(List.of(thinkStart, thinkEnd, callStart, callEnd, argKey, argKeyEnd, argVal, argValEnd, roleEnd));
        data.thinkingStartTag = thinkStart;
        // a call can come before the think block is closed
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd, callStart));
        // the model may spell the end-of-turn token out as text, which does not stop generation
        data.additionalStops = new ArrayList<>(List.of(roleEnd));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = role + "\n" + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        // With thinking on, the generation prompt opens the think block; with it off, the block is closed there
        boolean thinkOpen;
        if (inputs.hasContinuation()) {
            thinkOpen = inputs.continuation != ChatRequest.Continuation.CONTENT;
        } else {
            int lastOpen = data.generationPrompt.lastIndexOf(thinkStart);
            int lastClose = data.generationPrompt.lastIndexOf(thinkEnd);
            thinkOpen = lastOpen >= 0 && (lastClose < 0 || lastOpen > lastClose);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        data.parser = build(p -> {
            Parser end = p.end();
            // the parse input starts with the generation prompt, so the assistant opener may be read here
            Parser opener = p.optional(p.literal(role).plus(p.optional(p.space())));
            // the opening tag is optional; a missing close tag does not swallow a tool call
            Parser bodyEnd = thinkOpen ? p.untilOneOf(List.of(thinkEnd, callStart)) : p.untilOneOf(List.of(thinkEnd));
            Parser thinkBody = extractReasoning ? p.reasoning(bodyEnd) : p.content(bodyEnd);
            Parser reasoning = p.optional(p.optional(p.literal(thinkStart)).plus(thinkBody).plus(p.optional(p.literal(thinkEnd))));
            // text between the think block and the first tool call, and after the last one, is content
            Parser content = p.optional(p.content(p.untilOneOf(List.of(callStart))));
            // a trailing end-of-turn token is read instead of leaking into the content
            Parser tail = p.optional(p.content(p.until(roleEnd))).plus(p.optional(p.literal(roleEnd)));
            
            // the think block must close before the JSON, so the turn cannot end inside the reasoning
            if (hasResponseFormat) {
                Parser closedReasoning = p.literal(thinkStart).plus(thinkBody).plus(p.literal(thinkEnd));
                Parser responseFormat = p.content(p.schema(p.json(), "response-format", inputs.jsonSchema, false));
                return opener.plus(closedReasoning.then(responseFormat)).plus(end);
            }
            if (!hasTools || inputs.toolChoice.isNone()) return opener.plus(reasoning).plus(tail).plus(end);
            
            Parser[] toolChoices = {p.choice()};
            Parser argClose = p.toolArgClose(p.literal(argValEnd));
            Parser argString = p.rule("ling3-arg-string", p.toolArgStringValue(p.until(argValEnd)).plus(argClose));
            foreachFunction(inputs.tools, (toolIndex, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                List<Parser> requiredArgs = new ArrayList<>();
                List<Parser> optionalArgs = new ArrayList<>();
                // whitespace may come before each argument: the model writes newlines between them
                foreachParameter(function, (paramIndex, param) -> {
                    String ruleName = "ling3-arg-" + toolIndex + "-" + paramIndex;
                    EnumSet<ValueType> types = param.schema().valueTypes();
                    // strings are raw text up to the closing tag, other types JSON per their schema; each alternative
                    // reads the closing tag itself, so a JSON prefix cannot commit the choice before the tag matches
                    Parser argValue;
                    if (!types.contains(ValueType.STRING)) {
                        argValue = p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", param.schema())).plus(argClose);
                    } else if (types.equals(EnumSet.of(ValueType.STRING))) {
                        argValue = argString;
                    } else {
                        // the parser tries the JSON alternative first to type the value
                        argValue = p.gbnf(p.atomic(p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", param.schema())).plus(argClose)).or(argString),
                                "ling3-arg-string");
                    }
                    Parser arg = p.rule(ruleName, p.optional(p.space()).plus(p.toolArg(p.toolArgOpen(p.literal(argKey)
                                    .plus(p.toolArgName(p.literal(param.name()))).plus(p.literal(argKeyEnd)))
                            .plus(p.optional(p.space())).plus(p.literal(argVal)).plus(argValue))));
                    (param.required() ? requiredArgs : optionalArgs).add(arg);
                });
                // required arguments in any order, then optional ones in any order and number
                Parser args = p.permute("ling3-" + toolIndex + "-args", requiredArgs);
                if (!optionalArgs.isEmpty()) args = args.plus(p.zeroOrMore(p.choice(optionalArgs)));
                Parser call = p.tool(p.toolOpen(p.literal(callStart).plus(p.toolName(p.literal(name))).plus(p.optional(p.space())))
                        .plus(p.toolArgs(args)).plus(p.toolClose(p.optional(p.space()).plus(p.literal(callEnd)))));
                toolChoices[0] = toolChoices[0].or(p.rule("ling3-tool-" + toolIndex, call));
            });
            Parser calls = inputs.parallelToolCalls ? toolChoices[0].plus(p.zeroOrMore(p.space().plus(toolChoices[0]))) : toolChoices[0];
            Parser toolsSection = p.triggerRule("ling3-tool-call", calls.plus(p.space()).plus(p.optional(p.content(p.until(roleEnd))))
                    .plus(p.optional(p.literal(roleEnd))));
            Parser tools = inputs.toolChoice.isRequired() ? toolsSection : p.optional(toolsSection);
            return opener.plus(reasoning).plus(content).plus(tools).plus(tail).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !hasResponseFormat && !inputs.toolChoice.isRequired();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(callStart));
        }
        return data;
    }
}
