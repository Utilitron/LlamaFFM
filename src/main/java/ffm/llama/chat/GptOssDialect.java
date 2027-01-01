package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;
import ffm.llama.jinja.TemplateCaps;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** GPT-OSS, with the Harmony format's channels (common/parsers/gpt-oss.cpp) */
final class GptOssDialect extends Dialect {
    
    @Override
    String name() {
        return "GPT-OSS";
    }
    
    @Override
    TemplateCaps adjustCaps(TemplateCaps caps) {
        return caps.withReasoningEffortLevels(List.of("low", "medium", "high"));
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        List<Object> adjusted = reasoningAsThinking(inputs.messages);
        data.prompt = new ArrayList<>(tmpl.apply(inputs, adjusted));
        // During inference without a generation prompt, the return token becomes the end token (llama.cpp issue 15417)
        if (!inputs.addGenerationPrompt) replaceLast(data.prompt, "<|return|>", "<|end|>");
        data.generationPrompt = tmpl.generationPrompt(inputs, adjusted);
        data.supportsThinking = true;
        data.thinkingStartTag = "<|channel|>analysis<|message|>";
        data.thinkingEndTags = new ArrayList<>(List.of("<|end|>"));
        // These special tokens are required to parse properly
        data.preservedTokens = new ArrayList<>(List.of("<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>"));
        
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
        
        data.parser = build(inputs, p -> {
            Parser startAssistant = p.token("<|start|>").plus(p.literal("assistant"));
            Parser start = p.rule("start", startAssistant);
            Parser end = p.rule("end", p.token("<|end|>"));
            Parser content = p.rule("message-content", p.until(p.token("<|end|>")));
            Parser channel = p.token("<|channel|>").plus(p.literal("commentary").or(p.literal("analysis")));
            Parser constrainType = p.chars("[A-Za-z0-9_-]", 1, -1);
            Parser constraint = p.optional(p.chars("[ ]", 1, -1).plus(p.optional(p.token("<|constrain|>"))).plus(constrainType));
            
            // Occasionally, gpt-oss-20b prefixes channels with this commentary
            Parser strayCommentary = p.optional(p.token("<|channel|>").plus(p.literal("commentary")).plus(p.optional(p.literal(" to=assistant"))));
            Parser startAnalysis = strayCommentary.plus(p.token("<|channel|>")).plus(p.literal("analysis")).plus(p.token("<|message|>"));
            if (extractReasoning) p.rule("analysis", startAnalysis.plus(p.reasoning(content)).plus(end));
            else p.rule("analysis", p.content(startAnalysis.plus(content).plus(end)));
            
            Parser analysis = p.ref("analysis");
            Parser preamble = p.rule("preamble", p.token("<|channel|>").plus(p.literal("commentary")).plus(p.token("<|message|>"))
                    .plus(p.content(content)).plus(end));
            Parser finalMsg = p.rule("final", strayCommentary.plus(p.token("<|channel|>")).plus(p.literal("final")).plus(constraint)
                    .plus(p.token("<|message|>")).plus(p.content(content)));
            // Consume any unsolicited tool calls, such as to builtin functions
            Parser unsolicited = p.rule("unsolicited", p.atomic(p.optional(channel).plus(p.literal(" to=")).plus(content).plus(end)));
            Parser any = p.rule("any", preamble.or(analysis));
            
            if (hasResponseFormat) {
                Parser responseFormat = p.rule("response-format", p.token("<|channel|>").plus(p.literal("final")).plus(constraint)
                        .plus(p.token("<|message|>")).plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))));
                return p.zeroOrMore(start.plus(analysis)).plus(start).plus(responseFormat);
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser[] inRole = {p.choice()};
                Parser[] inChannel = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    Parser funcName = p.toolName(p.literal(name));
                    Parser args = p.toolArgs(p.schema(p.json(), "tool-" + toolIndex + "-schema", ChatPegBuilder.toolParameters(function), false));
                    // <|start|>assistant to=functions.NAME<|channel|>(commentary|analysis)[constraint]<|message|>ARGS
                    inRole[0] = inRole[0].or(p.rule("tool-" + toolIndex + "-in-role",
                            p.atomic(funcName.plus(channel).plus(constraint).plus(p.token("<|message|>"))).plus(args)));
                    // <|start|>assistant<|channel|>(commentary|analysis) to=functions.NAME[constraint]<|message|>ARGS
                    inChannel[0] = inChannel[0].or(p.rule("tool-" + toolIndex + "-in-channel",
                            p.atomic(funcName.plus(constraint).plus(p.token("<|message|>"))).plus(args)));
                });
                // The recipient prefix is the trigger, so the grammar constrains the name that follows it
                Parser toFunctions = p.toolOpen(p.literal(" to=functions."));
                Parser toolCall = p.choice(
                        p.triggerRule("tool-call-in-role", startAssistant.plus(toFunctions), inRole[0]),
                        p.triggerRule("tool-call-in-channel", startAssistant.plus(channel).plus(toFunctions), inChannel[0]));
                if (inputs.toolChoice.isRequired()) return p.zeroOrMore(start.plus(any)).plus(toolCall);
                return p.zeroOrMore(start.plus(any)).plus(toolCall.or(start.plus(finalMsg)));
            }
            return p.zeroOrMore(start.plus(any)).plus(start).plus(finalMsg.or(unsolicited));
        });
        
        if (includeGrammar) {
            // The grammar scans for the triggers itself, so the sampler runs it from the first token
            data.grammarLazy = false;
            data.buildGrammar(!hasResponseFormat && inputs.toolChoice.isAuto());
        }
        return data;
    }
}
