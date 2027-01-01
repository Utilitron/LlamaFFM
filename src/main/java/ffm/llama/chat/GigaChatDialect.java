package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** GigaChat 3 (common/parsers/gigachat-v3.cpp) */
final class GigaChatDialect extends Dialect {
    
    @Override
    String name() {
        return "GigaChatV3";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = false;
        data.preservedTokens = new ArrayList<>(List.of("<|message_sep|>\n\n", "<|role_sep|>\n"));
        
        if (inputs.hasContinuation()) {
            data.generationPrompt = "assistant<|role_sep|>\n" + inputs.continueMsg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean includeGrammar = hasTools && !inputs.toolChoice.isNone();
        String toolCallStartPrefix = "<|message_sep|>\n\nfunction call<|role_sep|>\n";
        
        data.parser = build(p -> {
            Parser ret;
            if (hasTools && !inputs.toolChoice.isNone()) {
                Parser toolChoice = p.choice();
                for (int i = 0; i < inputs.tools.size(); i++) {
                    Map<String, Object> function = function(map(inputs.tools.get(i)));
                    String name = string(function.get("name"));
                    Parser toolName = p.jsonMember("name", p.literal("\"").plus(p.toolName(p.literal(name))).plus(p.literal("\"")));
                    Parser toolArgs = p.jsonMember("arguments", p.toolArgs(p.schema(p.json(), "tool-" + i + "-schema", ChatPegBuilder.toolParameters(function), false)));
                    Parser toolOpen = p.toolOpen(p.literal("{").then(toolName));
                    toolChoice = toolChoice.or(p.rule("tool-" + i, toolOpen.then(",").then(toolArgs).then("}")));
                }
                int minCalls = inputs.toolChoice.isRequired() ? 1 : 0;
                // parallel tool calls are not supported
                Parser toolCall = p.rule("tool-call", p.literal(toolCallStartPrefix).plus(toolChoice));
                Parser toolCalls = p.triggerRule("tool-call-root", p.repeat(toolCall, minCalls, 1));
                ret = p.content(p.until("<|message_sep|>\n\n")).then(toolCalls);
            } else {
                ret = p.content(p.rest());
            }
            return p.literal("assistant<|role_sep|>\n").plus(ret);
        });
        
        if (includeGrammar) {
            data.grammarLazy = inputs.toolChoice.isAuto();
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(toolCallStartPrefix));
        }
        return data;
    }
}
