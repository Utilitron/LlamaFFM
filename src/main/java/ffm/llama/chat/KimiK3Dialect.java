package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Kimi K3, an XTML tagged format (common/parsers/kimi-k3.cpp): {@code open_tag(t, attrs)} is
 * {@code <|open|>t k="v"...<|sep|>} and {@code close_tag(t)} is {@code <|close|>t<|sep|>}; the assistant message is
 * {@code [think] [response] [tools] close_tag(message) <|end_of_msg|>}.
 */
final class KimiK3Dialect extends Dialect {
    
    @Override
    String name() {
        return "Kimi K3";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        
        String sep = "<|sep|>";
        String msgStart = "<|open|>message role=\"assistant\"<|sep|>";
        String thinkStart = "<|open|>think<|sep|>";
        String thinkEnd = "<|close|>think<|sep|>";
        String respStart = "<|open|>response<|sep|>";
        String respEnd = "<|close|>response<|sep|>";
        String toolsStart = "<|open|>tools<|sep|>";
        String toolsEnd = "<|close|>tools<|sep|>";
        String callStart = "<|open|>call tool=\"";
        String callEnd = "<|close|>call<|sep|>";
        String argStart = "<|open|>argument key=\"";
        String argEnd = "<|close|>argument<|sep|>";
        String msgEnd = "<|close|>message<|sep|>";
        String eomToken = "<|end_of_msg|>";
        
        // only the markers are special tokens: the tag names are words that prose uses too
        data.preservedTokens = new ArrayList<>(List.of("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"));
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasTools && !inputs.toolChoice.isNone();
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = msgStart + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + respStart + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser end = p.end();
            Parser start = p.optional(p.literal(msgStart));
            // the think section is always read, since the generation prompt opens it. Reasoning stops at its own
            // closer, or at the response opener if the model skips the closer
            Parser thinkBody = extractReasoning ? p.reasoning(p.untilOneOf(List.of(thinkEnd, respStart)))
                    : p.content(p.untilOneOf(List.of(thinkEnd, respStart)));
            Parser reasoning = p.optional(p.optional(p.literal(thinkStart)).plus(thinkBody).plus(p.optional(p.literal(thinkEnd))));
            // content runs to the response closer, or to the next section if cut off
            Parser response = p.optional(p.literal(respStart)).plus(p.content(p.untilOneOf(List.of(respEnd, toolsStart, msgEnd))))
                    .plus(p.optional(p.literal(respEnd)));
            // the end-of-generation token after the message closer reaches the parser as text
            Parser trailer = p.optional(p.literal(msgEnd)).plus(p.optional(p.literal(eomToken)));
            
            if (!hasTools || inputs.toolChoice.isNone()) return start.plus(reasoning).plus(response).plus(trailer).plus(end);
            
            Parser[] toolChoices = {p.choice()};
            foreachFunction(inputs.tools, (toolIndex, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                Map<String, Object> schema = ChatPegBuilder.toolParameters(function);
                // one tag per argument, with its JSON type in a type="..." attribute. The tool's schema says instead
                // whether the value is JSON or a literal string
                Parser args = p.eps();
                if (schema.get("properties") instanceof Map<?, ?> props && !props.isEmpty()) {
                    Parser argChoices = p.choice();
                    int paramIndex = 0;
                    for (Map.Entry<?, ?> prop : props.entrySet()) {
                        String key = (String) prop.getKey();
                        String type = prop.getValue() instanceof Map<?, ?> v && v.get("type") instanceof String t ? t : "string";
                        Parser value = type.equals("string") ? p.toolArgStringValue(p.until(argEnd)) : p.toolArgValue(p.until(argEnd));
                        // skip the trailing type="..." attribute: anything up to <|sep|>
                        argChoices = argChoices.or(p.rule("kimi-k3-arg-" + toolIndex + "-" + paramIndex++,
                                p.toolArg(p.toolArgOpen(p.literal(argStart)).plus(p.toolArgName(p.literal(key))).plus(p.literal("\""))
                                        .plus(p.until(sep)).plus(p.literal(sep)).plus(value).plus(p.toolArgClose(p.literal(argEnd))))));
                    }
                    args = p.zeroOrMore(argChoices);
                }
                // skip the trailing index="N" attribute the same way
                Parser call = p.tool(p.toolOpen(p.literal(callStart).plus(p.toolName(p.literal(name))).plus(p.literal("\""))
                        .plus(p.until(sep)).plus(p.literal(sep))).plus(p.toolArgs(args)).plus(p.toolClose(p.literal(callEnd))));
                toolChoices[0] = toolChoices[0].or(p.rule("kimi-k3-tool-" + toolIndex, call));
            });
            // all calls go in one tools section, then the message is closed. The message closer is part of the
            // trigger rule, or the lazy grammar would reject it once tool calls have started
            Parser toolsSection = p.triggerRule("kimi-k3-tool-call", p.literal(toolsStart).plus(p.oneOrMore(toolChoices[0]))
                    .plus(p.literal(toolsEnd)).plus(p.optional(p.literal(msgEnd))).plus(p.optional(p.literal(eomToken))));
            Parser tools = inputs.toolChoice.isRequired() ? toolsSection : p.optional(toolsSection);
            return start.plus(reasoning).plus(response).plus(tools).plus(trailer).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !inputs.toolChoice.isRequired();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(toolsStart));
        }
        return data;
    }
}
