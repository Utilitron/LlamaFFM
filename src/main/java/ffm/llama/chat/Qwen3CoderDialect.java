package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema.ValueType;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash (common/parsers/qwen3-coder.cpp) */
final class Qwen3CoderDialect extends Dialect {
    
    @Override
    String name() {
        return "Qwen3-Coder";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        String genPrefix = "<|im_start|>assistant\n";
        
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        
        boolean supportsReasoning = tmpl.source().contains("<think>");
        data.supportsThinking = supportsReasoning;
        data.preservedTokens = new ArrayList<>(List.of("<tool_call>", "</tool_call>"));
        boolean isQwen3Coder = !supportsReasoning;
        
        // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
        // "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is turned off.
        boolean compactThink = false;
        if (supportsReasoning) {
            ChatTemplate.GenerationParams probe = new ChatTemplate.GenerationParams();
            Map<String, Object> user = new LinkedHashMap<>();
            user.put("role", "user");
            user.put("content", "x");
            probe.messages = new ArrayList<>(List.of(user));
            probe.addGenerationPrompt = true;
            probe.enableThinking = false;
            try {
                compactThink = tmpl.generationPrompt(probe).endsWith("<think></think>");
            } catch (RuntimeException e) {
                // a template that cannot render without thinking keeps the default layout
            }
        }
        
        if (supportsReasoning) {
            data.thinkingStartTag = "<think>";
            // Both </think> and <tool_call> end reasoning. The newline variant comes first
            data.thinkingEndTags = compactThink ? new ArrayList<>(List.of("</think>", "<tool_call>"))
                    : new ArrayList<>(List.of("\n</think>", "</think>", "<tool_call>"));
            data.preservedTokens.addAll(List.of("<think>", "</think>"));
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrefix;
            if (supportsReasoning) {
                data.generationPrompt += (compactThink ? "<think>" : "<think>\n") + msg.reasoningContent();
                if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += compactThink ? "</think>" : "\n</think>\n\n";
            }
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(inputs, p -> {
            Parser generationPrompt = p.literal(genPrefix);
            
            // The template strips the newline before </think>, so leave it out of the reasoning
            Parser thinkEnd = p.literal("\n").plus(p.token("</think>")).or(p.token("</think>"));
            Parser thinkBody = p.until(thinkEnd.or(p.token("<tool_call>")));
            Parser thinkClose = thinkEnd.or(p.peek(p.token("<tool_call>")));
            
            Parser reasoningExtracted = p.optional(p.token("<think>").plus(p.space()).plus(p.reasoning(thinkBody)).plus(thinkClose));
            Parser reasoningSkipped = p.optional(p.token("<think>").plus(p.space()).plus(thinkBody).plus(thinkClose));
            
            Parser reasoning = p.eps();
            if (supportsReasoning && extractReasoning) reasoning = reasoningExtracted;
            
            if (hasResponseFormat) {
                // The answer must be bare JSON, so the think block is consumed even when it is not extracted
                if (supportsReasoning && !extractReasoning) reasoning = reasoningSkipped;
                return generationPrompt.plus(reasoning.then(p.content(p.schema(p.json(), "response-format", inputs.jsonSchema, false))));
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser argClose = p.toolArgClose(p.literal("\n</parameter>\n"));
                // The model may write an empty string with a single "\n"
                Parser argLead = p.gbnf(p.peek(p.literal("\n</parameter>\n")).or(p.literal("\n")).or(p.eps()), "");
                Parser argString = p.rule("xml-arg-string",
                        argLead.plus(p.through(p.toolArgStringValue(p.until("\n</parameter>\n")), argClose)));
                
                int minCalls = inputs.toolChoice.isRequired() ? 1 : 0;
                Parser more = inputs.parallelToolCalls ? p.zeroOrMore(p.ref("tool-call")) : p.eps();
                Parser[] starts = {p.token("<tool_call>")};
                Parser[] toolCalls = {p.choice()};
                Parser[] toolChoice = {p.choice()};
                
                ffm.llama.chat.peg.ChatPegBuilder.forEachTool(inputs.tools, inputs.toolChoice, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> requiredArgs = new ArrayList<>();
                    List<Parser> optionalArgs = new ArrayList<>();
                    
                    foreachParameter(function, (paramIndex, param) -> {
                        String ruleName = "tool-" + toolIndex + "-arg-" + paramIndex;
                        Parser argOpen = p.toolArgOpen(p.literal("<parameter=").plus(p.toolArgName(p.literal(param.name()))).plus(p.literal(">")));
                        EnumSet<ValueType> types = param.schema().valueTypes();
                        Parser argValue;
                        if (!types.contains(ValueType.STRING)) {
                            argValue = p.literal("\n").plus(p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", param.schema()))).plus(argClose);
                        } else if (types.equals(EnumSet.of(ValueType.STRING))) {
                            argValue = argString;
                        } else {
                            // The string alternative accepts any text, so the grammar only keeps the raw string
                            // rule. The parser still tries the JSON alternatives first to type the value.
                            Parser jsonValue = p.choice();
                            if (types.contains(ValueType.OBJECT)) jsonValue = jsonValue.or(p.jsonObject());
                            if (types.contains(ValueType.ARRAY)) jsonValue = jsonValue.or(p.jsonArray());
                            if (types.contains(ValueType.NUMBER) || types.contains(ValueType.INTEGER)) jsonValue = jsonValue.or(p.jsonNumber());
                            if (types.contains(ValueType.BOOLEAN)) jsonValue = jsonValue.or(p.jsonBool());
                            if (types.contains(ValueType.NULL)) jsonValue = jsonValue.or(p.jsonNull());
                            argValue = p.gbnf(p.atomic(p.literal("\n").plus(p.toolArgJsonValue(jsonValue)).plus(argClose)).or(argString), "xml-arg-string");
                        }
                        Parser argRule = p.rule(ruleName, p.toolArg(argOpen.plus(argValue)));
                        (param.required() ? requiredArgs : optionalArgs).add(argRule);
                    });
                    
                    // Accept required arguments in any order, as Qwen does not always adhere to the order provided
                    Parser args = p.permute("tool-" + toolIndex + "-args", requiredArgs);
                    if (!optionalArgs.isEmpty()) args = args.plus(p.zeroOrMore(p.choice(optionalArgs)));
                    
                    Parser opener = p.toolOpen(p.literal("<function=").plus(p.toolName(p.literal(name))).plus(p.literal(">")));
                    Parser body = p.literal("\n").plus(p.toolArgs(args)).plus(p.toolClose(p.literal("</function>\n")));
                    
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.tool(opener.plus(body))));
                    
                    if (isQwen3Coder) {
                        // Qwen3-Coder models sometimes omit <tool_call>, so the full <function=name> opener is also a trigger.
                        // Do not trigger on <function alone, it occurs in normal content, e.g. #include <functional>.
                        toolCalls[0] = toolCalls[0].or(p.triggerRule("tool-calls-" + toolIndex, opener,
                                body.plus(p.token("</tool_call>")).plus(p.space()).plus(more)));
                        starts[0] = starts[0].or(opener);
                    }
                });
                
                Parser toolCallBody = toolChoice[0].plus(p.token("</tool_call>")).plus(p.space());
                p.rule("tool-call", p.token("<tool_call>").plus(p.literal("\n")).plus(toolCallBody));
                toolCalls[0] = toolCalls[0].or(p.triggerRule("tool-calls", p.token("<tool_call>"), p.literal("\n").plus(toolCallBody).plus(more)));
                
                // The templates separate content from the tool calls with one or two newlines, stop the content before them
                Parser contentEnd = p.literal("\n\n").plus(starts[0]).or(p.literal("\n").plus(starts[0])).or(starts[0]);
                return generationPrompt.plus(reasoning.then(p.content(p.until(contentEnd))).then(p.repeat(toolCalls[0], minCalls, 1)));
            }
            
            return generationPrompt.plus(reasoning.then(p.content(p.rest())));
        });
        
        if (includeGrammar) {
            // The grammar scans for the triggers itself, so the sampler runs it from the first token
            data.grammarLazy = false;
            data.buildGrammar(!hasResponseFormat && inputs.toolChoice.isAuto());
        }
        return data;
    }
}
