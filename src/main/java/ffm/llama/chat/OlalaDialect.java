package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;
import ffm.llama.jinja.TemplateCaps;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * Olala (common/parsers/olala.cpp). An assistant turn is a sequence of channels,
 * {@code <|channel_start|>{name}<|content|>{text}<|channel_end|>}: analysis (reasoning), final (answer), then tools,
 * {@code <toolcalls><call id="{id}"><name>{name}</name><arguments>{json}</arguments></call>...</toolcalls>}.
 */
final class OlalaDialect extends Dialect {
    
    @Override
    String name() {
        return "Olala";
    }
    
    @Override
    TemplateCaps adjustCaps(TemplateCaps caps) {
        return caps.withReasoningEffortLevels(List.of("none", "low", "medium", "high"));
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        data.thinkingStartTag = "<|channel_start|>analysis<|content|>";
        data.thinkingEndTags = new ArrayList<>(List.of("<|channel_end|>"));
        data.preservedTokens = new ArrayList<>(List.of("<|im_start|>", "<|im_end|>", "<|channel_start|>", "<|channel_end|>", "<|content|>"));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "<|im_start|>assistant<|channel_start|>analysis<|content|>" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) {
                data.generationPrompt += "<|channel_end|><|channel_start|>final<|content|>" + msg.renderContent("\n\n");
            }
            data.append(data.generationPrompt);
        }
        
        boolean extractReasoning = inputs.extractReasoning;
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        data.parser = build(inputs, p -> {
            Parser channelStart = p.token("<|channel_start|>");
            Parser channelEnd = p.token("<|channel_end|>");
            Parser openContent = p.token("<|content|>");
            Parser start = p.token("<|im_start|>").plus(p.literal("assistant"));
            Parser text = p.until(p.token("<|channel_end|>"));
            Function<String, Parser> open = name -> channelStart.plus(p.literal(name)).plus(openContent);
            
            if (hasResponseFormat) {
                // The answer must be bare JSON, so the analysis channel is consumed even when it is not extracted
                Parser reasoning = extractReasoning ? p.reasoning(text) : text;
                Parser response = p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false));
                return start.plus(open.apply("analysis")).plus(reasoning).plus(channelEnd)
                        .plus(p.rule("response-format", open.apply("final").plus(response).plus(channelEnd)));
            }
            
            // Without extraction the analysis channel stays in the content with its markers
            Parser analysis = p.rule("analysis", extractReasoning ? open.apply("analysis").plus(p.reasoning(text)).plus(channelEnd)
                    : p.content(open.apply("analysis").plus(text).plus(channelEnd)));
            Parser finalMsg = p.rule("final", open.apply("final").plus(p.content(text)).plus(channelEnd));
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.tool(
                            p.toolOpen(p.literal("<call id=\"").plus(p.toolId(p.until("\""))).plus(p.literal("\">")).plus(p.space())
                                            .plus(p.literal("<name>")).plus(p.toolName(p.literal(name))).plus(p.literal("</name>")).plus(p.space())
                                            .plus(p.literal("<arguments>")))
                                    .plus(p.toolArgs(p.schema(p.json(), "tool-" + toolIndex + "-schema", ChatPegBuilder.toolParameters(function), false)))
                                    .plus(p.toolClose(p.literal("</arguments>").plus(p.space()).plus(p.literal("</call>")))))));
                });
                // The tools channel opener is the trigger, tool markup written in the answer stays content
                int minCalls = inputs.toolChoice.isRequired() ? 1 : 0;
                int maxCalls = inputs.parallelToolCalls ? -1 : 1;
                Parser tools = p.triggerRule("tools", open.apply("tools"), p.space().plus(p.literal("<toolcalls>")).plus(p.space())
                        .plus(p.repeat(toolChoice[0].plus(p.space()), minCalls, maxCalls)).plus(p.literal("</toolcalls>")).plus(p.space()).plus(channelEnd));
                if (inputs.toolChoice.isRequired()) return start.plus(analysis).plus(p.optional(finalMsg)).plus(tools);
                return start.plus(analysis).plus(tools.or(finalMsg.plus(p.optional(tools))));
            }
            return start.plus(analysis).plus(finalMsg);
        });
        
        if (includeGrammar) {
            // The grammar scans for the trigger itself, so the sampler runs it from the first token
            data.grammarLazy = false;
            data.buildGrammar(!hasResponseFormat && inputs.toolChoice.isAuto());
        }
        return data;
    }
}
