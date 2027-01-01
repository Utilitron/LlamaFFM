package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.json.Json;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * DeepSeek V3.2, V4 and V4.1, with DSML tool calls (common/parsers/deepseek.cpp). V4 names the tool call block
 * "tool_calls" instead of "function_calls", renders tool results in tool call order, and its non-thinking generation
 * prompt ends with a bare {@code </think>}. V4.1's tag names carry a leading space.
 */
final class DeepSeekDialect extends Dialect {
    
    private final boolean isV4;
    private final boolean isV41;
    
    DeepSeekDialect(String src) {
        isV4 = !src.contains("function_calls");
        isV41 = isV4 && src.contains("｜DSML｜ calls>");
    }
    
    @Override
    String name() {
        return "DeepSeek V3.2/V4/V4.1";
    }
    
    /** V4 renders consecutive tool results in one user block, in the order of the preceding assistant message's calls */
    private static List<Object> sortToolResults(List<Object> messages) {
        List<Object> adjusted = new ArrayList<>(messages);
        Map<String, Integer> callOrder = new HashMap<>();
        for (int i = 0; i < adjusted.size(); ) {
            Map<String, Object> msg = map(adjusted.get(i));
            String role = string(msg.get("role"));
            if (role.equals("assistant") && msg.get("tool_calls") instanceof List<?> calls && !calls.isEmpty()) {
                callOrder.clear();
                for (int idx = 0; idx < calls.size(); idx++) {
                    String id = string(map(calls.get(idx)).get("id"));
                    if (!id.isEmpty()) callOrder.put(id, idx);
                }
                i++;
                continue;
            }
            if (!role.equals("user") && !role.equals("tool")) {
                i++;
                continue;
            }
            // a run of user and tool messages renders into one user block
            List<Integer> toolPositions = new ArrayList<>();
            int runEnd = i;
            for (; runEnd < adjusted.size(); runEnd++) {
                String r = string(map(adjusted.get(runEnd)).get("role"));
                if (r.equals("tool")) toolPositions.add(runEnd);
                else if (!r.equals("user")) break;
            }
            if (toolPositions.size() > 1 && !callOrder.isEmpty()) {
                List<Object> results = new ArrayList<>();
                for (int pos : toolPositions) results.add(adjusted.get(pos));
                results.sort(Comparator.comparingInt(m -> callOrder.getOrDefault(string(map(m).get("tool_call_id")), 0)));
                for (int k = 0; k < toolPositions.size(); k++) adjusted.set(toolPositions.get(k), results.get(k));
            }
            i = runEnd;
        }
        return adjusted;
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        List<Object> adjustedMessages = isV4 ? sortToolResults(inputs.messages) : null;
        
        // V4.1 can declare tools on a system message instead of top-level "tools": parse calls to those too
        List<Object> tools = inputs.tools;
        if (isV41 && !hasTools(tools)) {
            for (Object m : inputs.messages) {
                Map<String, Object> msg = map(m);
                if ("system".equals(msg.get("role")) && msg.get("tools") instanceof List<?> list) {
                    tools = tools == null ? new ArrayList<>() : new ArrayList<>(tools);
                    tools.addAll(list);
                }
            }
        }
        List<Object> allTools = tools;
        
        boolean hasTools = hasTools(allTools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        
        Map<String, Object> additionalContext = null;
        if (isV4 && hasResponseFormat) {
            additionalContext = new LinkedHashMap<>();
            additionalContext.put("response_format", inputs.jsonSchema);
        }
        // V4.1 raises on anything but low/high/max or 1-100: map minimal to low, xhigh to max, medium to the default
        if (isV41 && inputs.extraContext.get("reasoning_effort") instanceof String effort
                && (effort.equals("minimal") || effort.equals("xhigh") || effort.equals("medium"))) {
            Object mapped = effort.equals("minimal") ? "low" : effort.equals("xhigh") ? "max" : Json.NULL;
            if (additionalContext == null) additionalContext = new LinkedHashMap<>();
            additionalContext.put("reasoning_effort", mapped);
        }
        
        String dsml = "｜DSML｜";
        String thinkStart = "<think>";
        String thinkEnd = "</think>";
        String tagSp = isV41 ? " " : "";
        String tcBlock = isV41 ? "calls" : isV4 ? "tool_calls" : "function_calls";
        String fcStart = "<" + dsml + tagSp + tcBlock + ">";
        String fcEnd = "</" + dsml + tagSp + tcBlock + ">";
        String invokeStart = "<" + dsml + tagSp + "invoke";
        String invokeEnd = "</" + dsml + tagSp + "invoke>";
        String paramStart = "<" + dsml + tagSp + "parameter";
        String paramEnd = "</" + dsml + tagSp + "parameter>";
        String genPrompt = "<｜Assistant｜>";
        String tcSeparator = "\n\n";
        
        data.prompt = new ArrayList<>(tmpl.apply(inputs, adjustedMessages, null, additionalContext));
        data.generationPrompt = tmpl.generationPrompt(inputs, adjustedMessages, null, additionalContext);
        data.supportsThinking = true;
        data.thinkingStartTag = thinkStart;
        data.thinkingEndTags = new ArrayList<>(List.of(thinkEnd, fcStart));
        data.preservedTokens = new ArrayList<>(List.of(dsml, thinkStart, thinkEnd));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            if (isV4 && msg.reasoningContent().isEmpty()) {
                data.generationPrompt = genPrompt + thinkEnd;
                if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += msg.renderContent("\n\n");
            } else {
                data.generationPrompt = genPrompt + thinkStart + msg.reasoningContent();
                if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            }
            data.append(data.generationPrompt);
        }
        
        boolean requireTools = inputs.toolChoice.isRequired();
        boolean hasToolCalls = hasTools && !inputs.toolChoice.isNone();
        
        data.parser = build(p -> {
            Parser generationPrompt = p.literal(genPrompt);
            Parser end = p.end();
            
            // the tool call section first, since the reasoning may need it
            Parser[] toolChoice = {p.choice()};
            if (hasToolCalls) {
                foreachFunction(allTools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    List<Parser> requiredParsers = new ArrayList<>();
                    List<Parser> optionalParsers = new ArrayList<>();
                    foreachParameter(function, (paramIndex, param) -> {
                        boolean isString = param.schema().mayBeString();
                        Parser arg = p.toolArg(p.toolArgOpen(p.literal(paramStart + " name=\"").plus(p.toolArgName(p.literal(param.name())))
                                        .plus(p.literal("\" string=\"" + (isString ? "true" : "false") + "\">")))
                                .plus(isString ? p.toolArgStringValue(p.until(paramEnd))
                                        : p.toolArgJsonValue(p.schema(p.json(), "tool-" + toolIndex + "-arg-" + paramIndex + "-schema", param.schema())))
                                .plus(p.toolArgClose(p.literal(paramEnd))));
                        Parser namedArg = p.rule("tool-" + toolIndex + "-arg-" + paramIndex, arg);
                        (param.required() ? requiredParsers : optionalParsers).add(namedArg);
                    });
                    Parser argsSeq = p.eps();
                    for (int i = 0; i < requiredParsers.size(); i++) {
                        if (i > 0) argsSeq = argsSeq.plus(p.space());
                        argsSeq = argsSeq.plus(requiredParsers.get(i));
                    }
                    if (!optionalParsers.isEmpty()) {
                        Parser anyOpt = p.choice();
                        for (Parser opt : optionalParsers) anyOpt = anyOpt.or(opt);
                        argsSeq = argsSeq.plus(p.repeat(p.space().plus(anyOpt), 0, -1));
                    }
                    Parser funcParser = p.tool(p.toolOpen(p.literal(invokeStart + " name=\"").plus(p.toolName(p.literal(name))).plus(p.literal("\">\n")))
                            .plus(argsSeq).plus(p.space()).plus(p.toolClose(p.literal(invokeEnd))));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, funcParser));
                });
            }
            
            Parser toolCalls = inputs.parallelToolCalls
                    ? p.triggerRule("tool-call", p.literal(fcStart).plus(p.space()).plus(toolChoice[0])
                            .plus(p.zeroOrMore(p.space().plus(toolChoice[0]))).plus(p.space()).plus(p.literal(fcEnd)))
                    : p.triggerRule("tool-call", p.literal(fcStart).plus(p.space()).plus(toolChoice[0]).plus(p.space()).plus(p.literal(fcEnd)));
            
            Parser reasoning = p.eps();
            Parser reasoningWithTc = p.eps();
            Parser obligatoryToolCalls = toolCalls;
            boolean allowReasoningWithTc = false;
            if (!requireTools) toolCalls = p.optional(toolCalls);
            
            if (extractReasoning && inputs.enableThinking) {
                // V4.1 renders a continuation without reasoning as "<｜Assistant｜></think>" even in thinking mode,
                // so consume the bare </think> too or it leaks into the content
                Parser block = p.literal(thinkStart).plus(p.reasoning(p.until(thinkEnd))).plus(p.literal(thinkEnd));
                reasoning = isV41 ? p.optional(block.or(p.literal(thinkEnd))) : p.optional(block);
                reasoningWithTc = p.literal(thinkStart).plus(p.reasoning(p.untilOneOf(List.of(tcSeparator + fcStart, fcStart, thinkEnd))))
                        .plus(p.space()).plus(obligatoryToolCalls);
                allowReasoningWithTc = true;
            } else if (extractReasoning) {
                // Thinking off: the generation prompt has an empty <think></think> (V3.2) or a bare </think> (V4)
                reasoning = isV4 ? p.optional(p.literal(thinkEnd))
                        : p.optional(p.literal(thinkStart).plus(p.until(thinkEnd)).plus(p.literal(thinkEnd)));
            }
            
            if (hasResponseFormat) {
                Parser responseFormat = p.rule("response-format", p.literal("```json").plus(p.space())
                        .plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))).plus(p.space()).plus(p.literal("```")));
                return generationPrompt.plus(reasoning).plus(responseFormat).plus(end);
            }
            if (!hasToolCalls) return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(end);
            
            Parser contentBeforeTools = p.negate(p.literal(thinkStart)).plus(p.content(p.untilOneOf(List.of(tcSeparator + fcStart, fcStart)))).plus(p.space());
            return allowReasoningWithTc
                    ? generationPrompt.plus(reasoningWithTc.or(reasoning.plus(contentBeforeTools).plus(toolCalls))).plus(end)
                    : generationPrompt.plus(reasoning).plus(contentBeforeTools).plus(toolCalls).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !hasResponseFormat && hasTools && !requireTools;
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(fcStart));
        }
        return data;
    }
}
