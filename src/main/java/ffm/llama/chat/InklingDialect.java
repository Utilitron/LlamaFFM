package ffm.llama.chat;

import ffm.llama.chat.peg.Parser;
import ffm.llama.jinja.Template;
import ffm.llama.json.Json;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * Inkling 1 and 2 (common/parsers/inkling.cpp). The assistant turn is a list of blocks, all closed by {@code <|end_message|>}:
 * <pre>
 *   &lt;|message_model|&gt;&lt;|content_thinking|&gt;...&lt;|end_message|&gt;
 *   &lt;|message_model|&gt;&lt;|content_text|&gt;...&lt;|end_message|&gt;
 *   &lt;|message_model|&gt;NAME&lt;|content_invoke_tool_json|&gt;{"name":"NAME","args":{...}}&lt;|end_message|&gt;
 * </pre>
 */
final class InklingDialect extends Dialect {
    
    @Override
    String name() {
        return "Inkling";
    }
    
    /**
     * The template makes one message block per content part, but a media marker comes inside the text of a message:
     * {@code <header><|content_text|>{media}text<|end_message|>} becomes
     * {@code <header>{media}<|end_message|><header><|content_text|>text<|end_message|>}
     */
    static List<Template.Part> splitMedia(List<Template.Part> parts) {
        String text = "<|content_text|>";
        String end = "<|end_message|>";
        String mediaBeg = "<__media_";
        String mediaEnd = "__>";
        List<Template.Part> out = new ArrayList<>();
        for (int i = 0; i < parts.size(); i++) {
            // the text block is a run of input parts [i, j), with at least one media part
            int j = i;
            boolean hasMedia = false;
            while (j < parts.size() && parts.get(j).fromInput()) {
                hasMedia = hasMedia || parts.get(j).media();
                j++;
            }
            boolean inTextBlock = hasMedia && !out.isEmpty() && !out.getLast().fromInput() && out.getLast().text().endsWith(text)
                    && j < parts.size() && parts.get(j).text().startsWith(end);
            int headerPos = inTextBlock ? out.getLast().text().lastIndexOf("<|message_") : -1;
            if (headerPos < 0) {
                out.add(parts.get(i));
                continue;
            }
            String last = out.getLast().text();
            String header = last.substring(headerPos, last.length() - text.length());
            
            // one segment per marker; neighbouring markers are merged into one media part
            List<Template.Part> segs = new ArrayList<>();
            for (int k = i; k < j; k++) {
                Template.Part part = parts.get(k);
                if (!part.media()) {
                    if (!part.text().isEmpty()) segs.add(part);
                    continue;
                }
                String rest = part.text();
                while (!rest.isEmpty()) {
                    int e = rest.indexOf(mediaEnd);
                    int len = rest.startsWith(mediaBeg) && e >= 0 ? e + mediaEnd.length() : rest.length();
                    segs.add(new Template.Part(rest.substring(0, len), part.fromInput(), part.media()));
                    rest = rest.substring(len);
                }
            }
            boolean prevText = false;
            for (int k = 0; k < segs.size(); k++) {
                boolean isMedia = segs.get(k).media();
                if (k > 0 && (isMedia || !prevText)) {
                    out.add(new Template.Part(end + header + (isMedia ? "" : text), false, false));
                } else if (k == 0 && isMedia) {
                    // mtmd opens the media block
                    Template.Part back = out.getLast();
                    out.set(out.size() - 1, new Template.Part(back.text().substring(0, back.text().length() - text.length()), back.fromInput(), back.media()));
                }
                out.add(segs.get(k));
                prevText = !isMedia;
            }
            i = j - 1;
        }
        return out;
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = splitMedia(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.supportsThinking = true;
        
        String header = "<|message_model|>";
        String think = "<|content_thinking|>";
        String text = "<|content_text|>";
        String toolJson = "<|content_invoke_tool_json|>";
        String end = "<|end_message|>";
        data.preservedTokens = new ArrayList<>(List.of(header, think, text, toolJson, end));
        data.thinkingStartTag = think;
        data.thinkingEndTags = new ArrayList<>(List.of(end));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = "";
            if (!msg.reasoningContent().isEmpty()) data.generationPrompt = header + think + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) {
                if (!data.generationPrompt.isEmpty()) data.generationPrompt += end;
                data.generationPrompt += header + text + msg.renderContent("\n\n");
            }
            data.append(data.generationPrompt);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean useTools = hasTools && !inputs.toolChoice.isNone();
        boolean extractReasoning = inputs.extractReasoning;
        
        data.parser = build(inputs, p -> {
            Parser headerP = p.token(header);
            Parser endP = p.token(end);
            Parser thinkP = p.token(think);
            Parser thinking = p.rule("thinking", extractReasoning ? thinkP.plus(p.reasoning(p.until(endP))).plus(endP)
                    : p.atomic(p.content(thinkP)).plus(p.content(p.until(endP).plus(endP))));
            Parser textP = p.rule("text", p.token(text).plus(p.content(p.until(endP))).plus(endP));
            
            if (hasResponseFormat) {
                Parser responseFormat = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false)));
                return p.zeroOrMore(headerP.plus(thinking)).plus(headerP).plus(p.token(text)).plus(responseFormat).plus(endP);
            }
            Parser blocks = p.zeroOrMore(headerP.plus(thinking.or(textP)));
            if (!useTools) return blocks;
            
            // the call takes the name in the JSON
            Parser toolJsonP = p.token(toolJson);
            Function<Parser, Parser> toolBody = jsonName -> p.toolOpen(p.literal("{"))
                    .then(p.jsonMember("name", p.literal("\"").plus(p.toolName(jsonName)).plus(p.literal("\""))))
                    .then(p.literal(","))
                    .then(p.jsonMember("args", p.toolArgs(p.json())))
                    .then(p.toolClose(p.literal("}")).plus(endP));
            
            if (inputs.toolChoice.isRequired()) {
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    String name = functionName(tool);
                    String quoted = Json.quote(name);
                    // The research model does not write a tool name before the tool call token
                    Parser jsonName = p.literal(quoted.substring(1, quoted.length() - 1));
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.tool(p.optional(p.literal(name)).plus(toolJsonP).plus(toolBody.apply(jsonName)))));
                });
                Parser calls = inputs.parallelToolCalls ? toolChoice[0].plus(p.zeroOrMore(headerP.plus(toolChoice[0]))) : toolChoice[0];
                return blocks.plus(headerP).plus(calls);
            }
            
            Parser name = p.until(toolJsonP);
            Parser body = toolBody.apply(p.stringContent('"'));
            Parser next = p.rule("tool-call", headerP.plus(p.tool(name.plus(toolJsonP).plus(body))));
            Parser more = inputs.parallelToolCalls ? p.zeroOrMore(next) : p.eps();
            Parser calls = headerP.plus(name).plus(p.triggerRule("tool-calls", toolJsonP, body.plus(more)));
            return blocks.plus(p.optional(calls));
        });
        
        if (hasResponseFormat || useTools) {
            data.grammarLazy = false;
            data.buildGrammar(!hasResponseFormat && inputs.toolChoice.isAuto());
        }
        return data;
    }
}
