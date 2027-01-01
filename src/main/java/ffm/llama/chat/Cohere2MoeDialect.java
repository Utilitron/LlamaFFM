package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;

/**
 * Cohere2 MoE ("North Code"): a fully marker-wrapped assistant turn, with reasoning, then either
 * {@code <|START_TEXT|>} content or {@code <|START_ACTION|>} JSON tool calls (common/parsers/cohere2moe.cpp)
 */
final class Cohere2MoeDialect extends Dialect {
    
    @Override
    String name() {
        return "Cohere2 MoE";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        String turnStart = "<|START_OF_TURN_TOKEN|>";
        String turnEnd = "<|END_OF_TURN_TOKEN|>";
        String chatbot = "<|CHATBOT_TOKEN|>";
        String user = "<|USER_TOKEN|>";
        String system = "<|SYSTEM_TOKEN|>";
        String thinkStart = "<|START_THINKING|>";
        String thinkEnd = "<|END_THINKING|>";
        String textStart = "<|START_TEXT|>";
        String textEnd = "<|END_TEXT|>";
        String actionStart = "<|START_ACTION|>";
        String actionEnd = "<|END_ACTION|>";
        String resultStart = "<|START_TOOL_RESULT|>";
        String resultEnd = "<|END_TOOL_RESULT|>";
        // the stable prefix of the generation prompt, before the forced <|START_THINKING|>
        String genPrefix = turnStart + chatbot;
        
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd));
        data.preservedTokens = new ArrayList<>(List.of(turnStart, turnEnd, chatbot, user, system, thinkStart, thinkEnd, textStart, textEnd,
                actionStart, actionEnd, resultStart, resultEnd));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = hasResponseFormat(inputs);
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrefix + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + textStart + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal(genPrefix);
            Parser end = p.end();
            Parser reasoning;
            if (extractReasoning) {
                reasoning = p.optional(p.literal(thinkStart).plus(p.reasoning(p.untilOneOf(List.of(thinkEnd, textStart, actionStart))))
                        .plus(p.optional(p.literal(thinkEnd))));
            } else {
                reasoning = p.optional(p.content(p.literal(thinkStart).plus(p.untilOneOf(List.of(thinkEnd, textStart, actionStart)))
                        .plus(p.optional(p.literal(thinkEnd)))));
            }
            Parser textContent = hasResponseFormat
                    ? p.literal(textStart).plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false)))
                            .plus(p.optional(p.literal(textEnd)))
                    : p.literal(textStart).plus(p.content(p.until(textEnd))).plus(p.optional(p.literal(textEnd)));
            
            if (!hasTools || inputs.toolChoice.isNone()) {
                return generationPrompt.plus(reasoning).plus(textContent).plus(p.optional(p.literal(turnEnd))).plus(end);
            }
            boolean requireTools = inputs.toolChoice.isRequired();
            ChatPegBuilder.JsonToolsOptions options = new ChatPegBuilder.JsonToolsOptions();
            options.nameKey = "tool_name";
            options.argsKey = "parameters";
            options.arrayWrapped = true;
            options.genCallIdKey = "tool_call_id";
            options.parametersOrder = List.of("tool_call_id", "tool_name", "parameters");
            Parser toolCalls = p.standardJsonTools(actionStart, actionEnd, inputs.tools, inputs.parallelToolCalls, true, options);
            // Content and tool calls are mutually exclusive in this format
            Parser body = requireTools ? toolCalls : p.choice(toolCalls, textContent);
            return generationPrompt.plus(reasoning).plus(body).plus(p.optional(p.literal(turnEnd))).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !hasResponseFormat && inputs.toolChoice.isAuto();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(actionStart));
        }
        return data;
    }
}
