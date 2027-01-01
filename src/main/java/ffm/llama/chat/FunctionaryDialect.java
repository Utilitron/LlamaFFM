package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.Parser;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Functionary v3.2: recipient-based, {@code >>>recipient\n{content}} (common/parsers/functionary-v3-2.cpp) */
final class FunctionaryDialect extends Dialect {
    
    @Override
    String name() {
        return "Functionary v3.2";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.preservedTokens = new ArrayList<>(List.of(">>>all"));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean includeGrammar = hasTools && !inputs.toolChoice.isNone();
        
        if (inputs.hasContinuation()) {
            data.generationPrompt = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>all\n" + inputs.continueMsg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            // content is >>>all\n{content}, a tool call >>>function_name\n{json_args}. The generation prompt ends with >>>
            Parser contentUntilTool = p.literal("all\n").plus(p.content(p.until(">>>")));
            Parser contentUntilEnd = p.literal("all\n").plus(p.content(p.rest()));
            Parser generationPrompt = p.literal("<|start_header_id|>assistant<|end_header_id|>\n\n>>>");
            
            if (!hasTools || inputs.toolChoice.isNone()) return generationPrompt.plus(contentUntilEnd).plus(p.end());
            
            Parser[] toolChoice = {p.choice()};
            foreachFunction(inputs.tools, (index, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                Parser toolParser = p.tool(p.toolOpen(p.toolName(p.literal(name)).plus(p.literal("\n")))
                        .plus(p.toolArgs(p.schema(p.json(), "tool-" + index + "-schema", ChatPegBuilder.toolParameters(function), false))));
                toolChoice[0] = toolChoice[0].or(p.rule("tool-" + index, toolParser));
            });
            
            Parser contentOnly = contentUntilEnd;
            Parser toolsOnly = p.triggerRule("tools", p.oneOrMore(toolChoice[0]));
            Parser contentAndTools = contentUntilTool.plus(toolsOnly);
            Parser ret;
            if (inputs.toolChoice.isRequired()) {
                ret = inputs.parallelToolCalls ? p.choice(contentAndTools, toolsOnly).plus(p.end())
                        : p.choice(contentUntilTool.plus(toolChoice[0]), toolsOnly).plus(p.end());
            } else if (inputs.parallelToolCalls) {
                ret = p.choice(contentAndTools, contentOnly, toolsOnly).plus(p.end());
            } else {
                Parser contentAndTool = contentUntilTool.plus(toolChoice[0]);
                ret = p.choice(contentAndTool, contentOnly, toolChoice[0]).plus(p.end());
            }
            return generationPrompt.plus(ret);
        });
        
        if (includeGrammar) {
            data.grammarLazy = inputs.toolChoice.isAuto();
            data.buildGrammar();
            // the model starts a tool call with a recipient other than "all"
            data.grammarTriggers.add(GrammarTrigger.pattern(">>>(?!all)"));
        }
        return data;
    }
}
