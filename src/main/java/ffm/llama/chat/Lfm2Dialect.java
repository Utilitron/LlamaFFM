package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * LFM2 and LFM2.5 (common/parsers/lfm2.cpp): almost Python-style tool calls, which may be parallel, in
 * {@code <|tool_call_start|>[name(args)]<|tool_call_end|>}, with optional {@code <think>} reasoning. LFM2 lists the
 * tools between special tokens, LFM2.5 as plain text.
 */
final class Lfm2Dialect extends Dialect {
    
    private final boolean toolListTokens;
    
    Lfm2Dialect(boolean toolListTokens) {
        this.toolListTokens = toolListTokens;
    }
    
    @Override
    String name() {
        return toolListTokens ? "LFM2" : "LFM2.5";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        String toolCallStart = "<|tool_call_start|>";
        String toolCallEnd = "<|tool_call_end|>";
        String thinkStart = "<think>";
        String thinkEnd = "</think>";
        String genPrompt = "<|im_start|>assistant\n";
        
        // the template reads reasoning from the "thinking" field
        List<Object> adjusted = new ArrayList<>();
        for (Object m : inputs.messages) {
            Map<String, Object> msg = map(m);
            if (msg.get("reasoning_content") instanceof String reasoning) {
                msg = new LinkedHashMap<>(msg);
                msg.put("thinking", reasoning);
            }
            adjusted.add(msg);
        }
        data.prompt = new ArrayList<>(tmpl.apply(inputs, adjusted));
        data.generationPrompt = tmpl.generationPrompt(inputs, adjusted);
        data.supportsThinking = true;
        data.preservedTokens = new ArrayList<>(List.of(toolCallStart, toolCallEnd, thinkStart, thinkEnd));
        if (toolListTokens) data.preservedTokens.addAll(List.of("<|tool_list_start|>", "<|tool_list_end|>"));
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        // only for templates that know <think>
        boolean extractReasoning = inputs.extractReasoning && tmpl.source().contains(thinkStart);
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrompt + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal(genPrompt);
            Parser end = p.end();
            Parser reasoning = p.eps();
            if (extractReasoning) reasoning = p.optional(p.literal(thinkStart).plus(p.reasoning(p.until(thinkEnd))).plus(p.literal(thinkEnd)));
            
            if (!hasTools || inputs.toolChoice.isNone()) {
                if (hasResponseFormat) {
                    Parser responseFormat = p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false));
                    return generationPrompt.plus(reasoning).plus(responseFormat).plus(end);
                }
                return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(end);
            }
            Parser toolCalls = p.rule("tool-calls", p.triggerRule("tool-call", p.literal(toolCallStart)
                    .plus(p.pythonStyleToolCalls(inputs.tools, inputs.parallelToolCalls, true, true)).plus(p.literal(toolCallEnd))));
            Parser content = p.content(p.until(toolCallStart));
            return generationPrompt.plus(reasoning).plus(content).plus(toolCalls).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired()));
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(toolCallStart));
        }
        return data;
    }
}
