package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;
import ffm.llama.jinja.TemplateCaps;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * LLM-jp-4.1: the GPT-OSS (Harmony) format, with a space after every special token, and parallel tool calls as
 * consecutive assistant messages, all but the last closed by {@code <|end|>} (common/parsers/llm-jp-harmony.cpp)
 */
final class LlmJpHarmonyDialect extends Dialect {
    
    @Override
    String name() {
        return "LLM-jp Harmony v1";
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
        if (!inputs.addGenerationPrompt) replaceLast(data.prompt, "<|return|>", "<|end|>");
        data.generationPrompt = tmpl.generationPrompt(inputs, adjusted);
        data.supportsThinking = true;
        data.thinkingStartTag = "<|channel|>analysis<|message|>";
        data.thinkingEndTags = new ArrayList<>(List.of("<|end|>"));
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
        
        data.parser = build(p -> {
            // the tokenizer's space after special tokens; not p.space(), since GBNF's space allows one space only
            Parser sp = p.chars("[ ]", 0, -1);
            Parser channelTag = p.literal("<|channel|>").plus(sp);
            // one space only: keep an intentional leading space in the body
            Parser message = p.literal("<|message|>").plus(p.optional(p.literal(" ")));
            
            Parser start = p.rule("start", p.literal("<|start|>").plus(sp).plus(p.literal("assistant")));
            Parser end = p.rule("end", p.literal("<|end|>"));
            Parser content = p.rule("message-content", p.until("<|end|>"));
            Parser channel = channelTag.plus(p.literal("commentary").or(p.literal("analysis")));
            Parser constrainType = p.chars("[A-Za-z0-9_-]", 1, -1);
            Parser constraint = p.optional(p.space().plus(p.optional(p.literal("<|constrain|>").plus(sp))).plus(constrainType));
            
            Parser startAnalysis = channelTag.plus(p.literal("analysis")).plus(message);
            if (extractReasoning) p.rule("analysis", startAnalysis.plus(p.reasoning(content)).plus(end));
            else p.rule("analysis", p.content(startAnalysis.plus(content).plus(end)));
            
            Parser analysis = p.ref("analysis");
            Parser preamble = p.rule("preamble", channelTag.plus(p.literal("commentary")).plus(message).plus(p.content(content)).plus(end));
            Parser finalMsg = p.rule("final", channelTag.plus(p.literal("final")).plus(message).plus(p.content(content)));
            Parser any = p.rule("any", preamble.or(analysis));
            
            if (hasResponseFormat) {
                Parser responseFormat = p.rule("response-format", channelTag.plus(p.literal("final")).plus(constraint).plus(message)
                        .plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))));
                return p.zeroOrMore(start.plus(analysis)).plus(start).plus(responseFormat);
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    Parser funcName = p.literal(" to=functions.").plus(p.toolName(p.literal(name)));
                    Parser args = p.toolArgs(p.schema(p.json(), "tool-" + toolIndex + "-schema", ChatPegBuilder.toolParameters(function), false));
                    // <|start|>assistant to=functions.NAME<|channel|>(commentary|analysis)[constraint]<|message|>ARGS
                    Parser toolInRole = p.tool(p.toolOpen(funcName.plus(channel).plus(constraint).plus(message)).plus(args));
                    // <|channel|>(commentary|analysis) to=functions.NAME[constraint]<|message|>ARGS
                    Parser toolInChannel = p.tool(p.toolOpen(channel.plus(funcName).plus(constraint).plus(message)).plus(args));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, toolInRole.or(toolInChannel)));
                });
                // parallel calls are separated by <|end|>; inside the trigger rule so the lazy grammar covers all of them
                Parser toolCalls = inputs.parallelToolCalls ? toolChoice[0].plus(p.zeroOrMore(end.plus(start).plus(toolChoice[0]))) : toolChoice[0];
                Parser toolCall = p.triggerRule("tool-call", toolCalls);
                if (inputs.toolChoice.isRequired()) return p.zeroOrMore(start.plus(any)).plus(start).plus(toolCall);
                return p.zeroOrMore(start.plus(any)).plus(start).plus(toolCall.or(finalMsg));
            }
            return p.zeroOrMore(start.plus(any)).plus(start).plus(finalMsg);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired()));
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.pattern("^\\s+to$"));
            data.grammarTriggers.add(GrammarTrigger.pattern("^<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to=functions$"));
            data.grammarTriggers.add(GrammarTrigger.pattern("<\\|start\\|>\\s*assistant(\\s+to)"));
            data.grammarTriggers.add(GrammarTrigger.pattern("<\\|start\\|>\\s*assistant(<\\|channel\\|>\\s*(?:commentary|analysis)\\s+to)"));
        }
        return data;
    }
}
