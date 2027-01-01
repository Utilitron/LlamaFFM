package ffm.llama.chat;

import ffm.llama.chat.peg.AstArena;
import ffm.llama.chat.peg.AstNode;
import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.ChatPegMapper;
import ffm.llama.chat.peg.ParseResult;
import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema;
import ffm.llama.json.Json;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * MiniMax-M3 (common/parsers/minimax-m3.cpp): every tool tag has the namespace token {@code ]<]minimax[>[} before it,
 * and an argument's tag is its name, with values as XML to any depth
 */
final class MiniMaxM3Dialect extends Dialect {
    
    static final String TOOL_ARG_OBJECT = "tool-arg-object";
    static final String TOOL_ARG_ARRAY = "tool-arg-array";
    static final String TOOL_ARG_ITEM = "tool-arg-item";
    
    private static final String NS = "]<]minimax[>[";
    
    @Override
    String name() {
        return "MiniMax-M3";
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        data.mapper = Mapper::new;
        data.supportsThinking = true;
        data.thinkingStartTag = "<mm:think>";
        data.thinkingEndTags = new ArrayList<>(List.of("</mm:think>"));
        
        String thinkStart = "<mm:think>";
        String thinkEnd = "</mm:think>";
        String fcStart = NS + "<tool_call>";
        String fcEnd = NS + "</tool_call>";
        String invokeEnd = NS + "</invoke>";
        data.preservedTokens = new ArrayList<>(List.of(NS, "<tool_call>", "</tool_call>", thinkStart, thinkEnd));
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean extractReasoning = inputs.extractReasoning;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        String genPrompt = data.generationPrompt;
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = genPrompt + thinkStart + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += thinkEnd + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        data.parser = build(p -> {
            Parser generationPrompt = p.prefix(genPrompt, thinkStart);
            Parser end = p.end();
            Parser reasoning = p.eps();
            if (extractReasoning) {
                Parser block = inputs.enableThinking
                        ? p.literal(thinkStart).plus(p.space()).plus(p.through(p.reasoning(p.until(thinkEnd)), thinkEnd))
                        : p.literal(thinkStart).plus(p.through(p.until(thinkEnd), thinkEnd));
                // A turn without reasoning starts with a bare </mm:think>, from the generation prompt or the model
                reasoning = p.optional(p.choice(block, p.literal(thinkEnd)));
            }
            
            if (hasResponseFormat) {
                Parser responseFormat = p.rule("response-format", p.literal("```json").plus(p.space())
                        .plus(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false))).plus(p.space()).plus(p.literal("```")));
                return generationPrompt.plus(reasoning).plus(responseFormat).plus(end);
            }
            if (!hasTools || inputs.toolChoice.isNone()) return generationPrompt.plus(reasoning).plus(p.content(p.rest())).plus(end);
            
            Parser[] toolChoice = {p.choice()};
            foreachFunction(inputs.tools, (toolIndex, tool) -> {
                Map<String, Object> function = function(tool);
                String name = string(function.get("name"));
                JsonSchema doc = JsonSchema.of(ChatPegBuilder.toolParameters(function));
                Values values = new Values(p);
                Parser invokeBody = p.eps();
                if (doc.root.kind == JsonSchema.Kind.OBJECT) invokeBody = values.membersOf(doc.root, "tool-" + toolIndex + "-arg");
                Parser funcParser = p.tool(p.toolOpen(p.literal(NS + "<invoke name=\"").plus(p.toolName(p.literal(name))).plus(p.literal("\">")))
                        .plus(p.space()).plus(invokeBody).plus(p.space()).plus(p.toolClose(p.literal(invokeEnd))));
                toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, funcParser));
            });
            boolean requireTools = inputs.toolChoice.isRequired();
            Parser toolCalls = inputs.parallelToolCalls
                    ? p.triggerRule("tool-call", p.literal(fcStart).plus(p.space()).plus(toolChoice[0]).plus(p.zeroOrMore(p.space().plus(toolChoice[0])))
                            .plus(p.space()).plus(p.literal(fcEnd)))
                    : p.triggerRule("tool-call", p.literal(fcStart).plus(p.space()).plus(toolChoice[0]).plus(p.space()).plus(p.literal(fcEnd)));
            if (!requireTools) toolCalls = p.optional(toolCalls);
            Parser contentBeforeTools = p.content(p.until(fcStart));
            return generationPrompt.plus(reasoning).plus(contentBeforeTools).plus(toolCalls).plus(end);
        });
        
        if (includeGrammar) {
            data.grammarLazy = !(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired()));
            data.buildGrammar();
            data.grammarTriggers.add(GrammarTrigger.word(fcStart));
        }
        return data;
    }
    
    /** Argument values, which the template writes out as XML to any depth (its to_xml() macro) */
    private record Values(ChatPegBuilder p) {
        
        Parser elementOf(String tag, JsonSchema.Node schema, String ruleName) {
            String close = NS + "</" + tag + ">";
            return p.rule(ruleName, p.toolArg(p.toolArgOpen(p.literal(NS + "<").plus(p.toolArgName(p.literal(tag))).plus(p.literal(">")))
                    .plus(valueOf(schema, ruleName, close))));
        }
        
        Parser valueOf(JsonSchema.Node schema, String ruleName, String close) {
            Parser closeTag = p.toolArgClose(p.literal(close));
            // A string accepts anything, so a union with a string alternative is a string
            if (schema.mayBeString()) return p.through(p.toolArgStringValue(p.until(close)), closeTag);
            if (schema.kind == JsonSchema.Kind.ANY_OF) {
                List<Parser> choices = new ArrayList<>();
                int index = 0;
                for (JsonSchema.Node alternative : schema.children) choices.add(valueOf(alternative, ruleName + "-" + index++, close));
                return p.choice(choices);
            }
            if (schema.kind == JsonSchema.Kind.OBJECT && !schema.properties.isEmpty()) {
                return p.tag(TOOL_ARG_OBJECT, membersOf(schema, ruleName)).plus(p.space()).plus(closeTag);
            }
            if (schema.kind == JsonSchema.Kind.ARRAY) {
                String itemClose = NS + "</item>";
                Parser item = p.rule(ruleName + "-item", p.tag(TOOL_ARG_ITEM, p.literal(NS + "<item>").plus(valueOf(schema.items, ruleName + "-item", itemClose))));
                return p.tag(TOOL_ARG_ARRAY, p.repeat(p.space().plus(item), 0, -1)).plus(p.space()).plus(closeTag);
            }
            return p.toolArgJsonValue(p.schema(p.json(), ruleName + "-schema", schema)).plus(closeTag);
        }
        
        /** Required properties in schema order, then any number of optional ones in any order */
        Parser membersOf(JsonSchema.Node object, String rulePrefix) {
            List<Parser> requiredElements = new ArrayList<>();
            List<Parser> optionalElements = new ArrayList<>();
            for (int i = 0; i < object.properties.size(); i++) {
                JsonSchema.Property prop = object.properties.get(i);
                Parser element = elementOf(prop.name(), prop.schema(), rulePrefix + "-" + i);
                (prop.required() ? requiredElements : optionalElements).add(element);
            }
            Parser members = p.eps();
            for (int i = 0; i < requiredElements.size(); i++) {
                if (i > 0) members = members.plus(p.space());
                members = members.plus(requiredElements.get(i));
            }
            if (!optionalElements.isEmpty()) {
                Parser anyOptional = p.choice();
                for (Parser element : optionalElements) anyOptional = anyOptional.or(element);
                members = members.plus(p.repeat(p.space().plus(anyOptional), 0, -1));
            }
            return members;
        }
    }
    
    /** Reads the XML arguments as JSON (common_chat_peg_minimax_m3_mapper) */
    static final class Mapper extends ChatPegMapper {
        
        @Override
        public void fromAst(AstArena arena, ParseResult result) {
            for (int id : result.nodes()) visit(arena, id);
        }
        
        private void visit(AstArena arena, int id) {
            AstNode node = arena.get(id);
            switch (node.tag()) {
                case ChatPegBuilder.REASONING -> reasoningContent.append(node.text());
                case ChatPegBuilder.CONTENT -> content.append(node.text());
                case ChatPegBuilder.TOOL -> {
                    int nameId = arena.findByTag(node, ChatPegBuilder.TOOL_NAME);
                    if (nameId != AstArena.INVALID) {
                        ToolCallBuilder call = new ToolCallBuilder();
                        call.name = arena.get(nameId).text();
                        call.arguments = containerToJson(arena, node, true, !node.partial());
                        toolCalls.add(call);
                    }
                }
                default -> {
                    for (int child : node.children()) visit(arena, child);
                }
            }
        }
        
        private static void collect(AstArena arena, AstNode node, String tag, List<Integer> out) {
            for (int childId : node.children()) {
                AstNode child = arena.get(childId);
                if (child.tag().equals(tag)) out.add(childId);
                else collect(arena, child, tag, out);
            }
        }
        
        private static int valueOf(AstArena arena, AstNode node) {
            for (int childId : node.children()) {
                String tag = arena.get(childId).tag();
                if (tag.equals(ChatPegBuilder.TOOL_ARG_VALUE) || tag.equals(ChatPegBuilder.TOOL_ARG_STRING_VALUE)
                        || tag.equals(TOOL_ARG_OBJECT) || tag.equals(TOOL_ARG_ARRAY)) {
                    return childId;
                }
            }
            return AstArena.INVALID;
        }
        
        private static String memberToJson(AstArena arena, AstNode node) {
            int nameId = arena.findByTag(node, ChatPegBuilder.TOOL_ARG_NAME);
            if (nameId == AstArena.INVALID) return "";
            return Json.quote(arena.get(nameId).text()) + ":" + valueToJson(arena, valueOf(arena, node), !node.partial());
        }
        
        private static String containerToJson(AstArena arena, AstNode node, boolean isObject, boolean closed) {
            String tag = isObject ? ChatPegBuilder.TOOL_ARG : TOOL_ARG_ITEM;
            List<Integer> entries = new ArrayList<>();
            collect(arena, node, tag, entries);
            StringBuilder result = new StringBuilder(isObject ? "{" : "[");
            boolean addComma = false;
            for (int entryId : entries) {
                AstNode entry = arena.get(entryId);
                String text = isObject ? memberToJson(arena, entry) : valueToJson(arena, valueOf(arena, entry), !entry.partial());
                if (text.isEmpty()) continue;
                if (addComma) result.append(',');
                addComma = true;
                result.append(text);
            }
            if (closed) result.append(isObject ? '}' : ']');
            return result.toString();
        }
        
        private static String valueToJson(AstArena arena, int id, boolean closed) {
            if (id == AstArena.INVALID) return "";
            AstNode node = arena.get(id);
            if (node.tag().equals(TOOL_ARG_OBJECT)) return containerToJson(arena, node, true, closed);
            if (node.tag().equals(TOOL_ARG_ARRAY)) return containerToJson(arena, node, false, closed);
            if (node.tag().equals(ChatPegBuilder.TOOL_ARG_STRING_VALUE)) return "\"" + escapeJsonStringInner(node.text()) + (closed ? "\"" : "");
            // Numbers and booleans are written as they are by the template
            return node.text();
        }
    }
}
