package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema.ValueType;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * K2 Horizon (common/parsers/k2-horizon.cpp): reasoning in {@code <ifm|think>}, or {@code <ifm|think_fast>} and
 * {@code <ifm|think_faster>} for medium and low reasoning effort, and tool calls in
 * {@code <ifm|tool_calls><ifm|tool_call>...</ifm|tool_call></ifm|tool_calls>}, as XML arguments by default or JSON
 */
final class K2HorizonDialect extends Dialect {
    
    @Override
    String name() {
        return "K2 Horizon";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        // The template requires a thinking field on every assistant message
        List<Object> messages = new ArrayList<>();
        for (Object m : inputs.messages) {
            Map<String, Object> msg = map(m);
            if ("assistant".equals(msg.get("role")) && !msg.containsKey("reasoning_content")) {
                msg = new LinkedHashMap<>(msg);
                msg.put("reasoning_content", "");
            }
            messages.add(msg);
        }
        data.prompt = new ArrayList<>(tmpl.apply(inputs, messages));
        data.generationPrompt = tmpl.generationPrompt(inputs, messages);
        data.supportsThinking = true;
        
        String effort = inputs.extraContext.get("reasoning_effort") instanceof String s ? s : "high";
        String callFormat = inputs.extraContext.get("tool_call_format") instanceof String s ? s : "xml";
        
        // Templates that read enable_thinking turn it off with an empty <ifm|think></ifm|think> for every effort
        boolean thinkingOff = !inputs.enableThinking && tmpl.source().contains("enable_thinking");
        String think = thinkingOff ? "ifm|think" : effort.equals("medium") ? "ifm|think_fast" : effort.equals("low") ? "ifm|think_faster" : "ifm|think";
        
        String genPrefix = "<|ifm|im_start|>assistant\n";
        String thinkStart = "<" + think + ">";
        String thinkEnd = "</" + think + ">";
        String sectionStart = "<ifm|tool_calls>";
        String sectionEnd = "</ifm|tool_calls>";
        String callStart = "<ifm|tool_call>";
        String callEnd = "</ifm|tool_call>";
        String argKey = "<ifm|arg_key>";
        String argKeyEnd = "</ifm|arg_key>";
        String argType = "<ifm|arg_type>";
        String argTypeEnd = "</ifm|arg_type>";
        String argVal = "<ifm|arg_value>";
        String argValEnd = "</ifm|arg_value>";
        
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd));
        // The models sometimes close medium and low reasoning with the generic </ifm|think>
        if (!think.equals("ifm|think")) data.thinkingEndTags.add("</ifm|think>");
        data.preservedTokens = new ArrayList<>(data.thinkingEndTags);
        data.preservedTokens.addAll(List.of(thinkStart, sectionStart, sectionEnd, callStart, callEnd, argKey, argKeyEnd, argType, argTypeEnd, argVal, argValEnd));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        // A tool call may start before the thought is closed; the real closers stay first
        List<String> thinkClosers = List.copyOf(data.thinkingEndTags);
        data.thinkingEndTags.add(sectionStart);
        List<String> thinkingEndTags = List.copyOf(data.thinkingEndTags);
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrefix + thinkStart + "\n" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal(genPrefix);
            Parser thinkEndChoice = p.choice();
            for (String tag : thinkClosers) thinkEndChoice = thinkEndChoice.or(p.literal(tag));
            Parser thinkEndP = thinkEndChoice;
            Parser thinkBody = p.untilOneOf(thinkingEndTags);
            // Peek only, because the tool call rule reads <ifm|tool_calls>
            Function<Parser, Parser> thinkBlock = body -> p.optional(p.literal(thinkStart).plus(p.space()).plus(body)
                    .plus(thinkEndP.or(p.peek(p.literal(sectionStart)))));
            Parser reasoning = extractReasoning ? thinkBlock.apply(p.reasoning(thinkBody)) : p.eps();
            
            if (hasResponseFormat) {
                // The answer must be bare JSON, so the think block is read even when it is not extracted
                Parser thoughts = extractReasoning ? reasoning : thinkBlock.apply(thinkBody);
                return generationPrompt.plus(thoughts.then(p.content(p.schema(p.json(), "response-format", inputs.jsonSchema, false))));
            }
            if (!hasTools || inputs.toolChoice.isNone()) return generationPrompt.plus(reasoning.then(p.content(p.rest())));
            
            Parser[] toolChoice = {p.choice()};
            if (callFormat.equals("json")) {
                toolChoice[0] = p.standardJsonTools(callStart, callEnd, inputs.tools, false, true, new ChatPegBuilder.JsonToolsOptions());
            } else {
                Parser argClose = p.toolArgClose(p.literal(argValEnd));
                Parser argString = p.rule("xml-arg-string", p.through(p.toolArgStringValue(p.until(argValEnd)), argClose));
                // The models leave out <ifm|arg_type> even when asked for xml_typed
                Parser argTypeP = callFormat.equals("xml_typed")
                        ? p.optional(p.literal(argType).plus(p.until(argTypeEnd)).plus(p.literal(argTypeEnd)).plus(p.space())) : p.eps();
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> requiredArgs = new ArrayList<>();
                    List<Parser> optionalArgs = new ArrayList<>();
                    foreachParameter(function, (paramIndex, param) -> {
                        String ruleName = "tool-" + toolIndex + "-arg-" + paramIndex;
                        EnumSet<ValueType> types = param.schema().valueTypes();
                        Parser argValue = argString;
                        if (!types.contains(ValueType.STRING)) {
                            argValue = p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", param.schema())).plus(argClose);
                        }
                        if (types.contains(ValueType.STRING) && !types.equals(EnumSet.of(ValueType.STRING))) {
                            // The string alternative accepts any text, so only the parser needs the JSON alternatives
                            Parser jsonValue = p.choice();
                            if (types.contains(ValueType.OBJECT)) jsonValue = jsonValue.or(p.jsonObject());
                            if (types.contains(ValueType.ARRAY)) jsonValue = jsonValue.or(p.jsonArray());
                            if (types.contains(ValueType.NUMBER) || types.contains(ValueType.INTEGER)) jsonValue = jsonValue.or(p.jsonNumber());
                            if (types.contains(ValueType.BOOLEAN)) jsonValue = jsonValue.or(p.jsonBool());
                            if (types.contains(ValueType.NULL)) jsonValue = jsonValue.or(p.jsonNull());
                            argValue = p.gbnf(p.atomic(p.toolArgJsonValue(jsonValue).plus(argClose)).or(argString), "xml-arg-string");
                        }
                        Parser arg = p.space().plus(p.toolArg(p.toolArgOpen(p.literal(argKey).plus(p.toolArgName(p.literal(param.name()))).plus(p.literal(argKeyEnd)))
                                .then(argTypeP.plus(p.literal(argVal)).plus(argValue))));
                        (param.required() ? requiredArgs : optionalArgs).add(p.rule(ruleName, arg));
                    });
                    Parser args = p.permute("tool-" + toolIndex + "-args", requiredArgs);
                    if (!optionalArgs.isEmpty()) args = args.plus(p.zeroOrMore(p.choice(optionalArgs)));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.tool(
                            p.toolOpen(p.literal(callStart).plus(p.toolName(p.literal(name))).plus(p.literal("\n"))).plus(p.toolArgs(args))
                                    .then(p.toolClose(p.literal(callEnd))))));
                });
            }
            boolean required = inputs.toolChoice.isRequired();
            Parser calls = inputs.parallelToolCalls ? toolChoice[0].plus(p.zeroOrMore(p.space().plus(toolChoice[0]))) : toolChoice[0];
            Parser toolCalls = p.triggerRule("tool-calls", p.repeat(p.literal(sectionStart).then(calls).then(p.literal(sectionEnd)), required ? 1 : 0, 1));
            // Keep thinking inline when required calls bypass the content parser
            Parser reasoningP = required && !extractReasoning ? p.content(thinkBlock.apply(thinkBody)) : reasoning;
            // A required call follows the reasoning directly, the models otherwise keep writing content
            Parser content = required ? p.eps() : p.content(p.until(sectionStart));
            return generationPrompt.plus(reasoningP.then(content).then(toolCalls));
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || inputs.toolChoice.isRequired());
            data.buildGrammar();
            if (data.grammarLazy) data.grammarTriggers.add(GrammarTrigger.word(sectionStart));
        }
        return data;
    }
}
