package ffm.llama.chat;

import ffm.llama.chat.peg.AstArena;
import ffm.llama.chat.peg.AstNode;
import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.ChatPegMapper;
import ffm.llama.chat.peg.ParseResult;
import ffm.llama.chat.peg.Parser;
import ffm.llama.grammar.JsonSchema;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Gemma 4, with tool call arguments in its own value syntax (common/parsers/gemma4.cpp) */
final class Gemma4Dialect extends Dialect {
    
    // The tags of the Gemma 4 argument syntax. The parser may wrap them in any rules
    static final String STRING = "gemma4-string";
    static final String STRING_CONTENT = "gemma4-string-content";
    static final String NUMBER = "gemma4-number";
    static final String BOOL = "gemma4-bool";
    static final String NULL = "gemma4-null";
    static final String ARRAY = "gemma4-array";
    static final String DICT = "gemma4-dict";
    static final String DICT_KV = "gemma4-dict-kv";
    static final String DICT_KEY = "gemma4-dict-key";
    static final String DICT_KEY_NAME = "gemma4-dict-key-name";
    
    private static final int RECURSIVE_LIMIT = 128;
    
    @Override
    String name() {
        return "Gemma4";
    }
    
    /** The Gemma 4 value parsers */
    private static void valueRules(ChatPegBuilder p) {
        // The tags are what the mapper reads, the rules may wrap them freely
        Parser stringDelim = p.token("<|\"|>");
        p.rule("gemma4-string", p.tag(STRING, stringDelim.plus(p.tag(STRING_CONTENT, p.until(stringDelim))).plus(stringDelim)));
        p.rule("gemma4-bool", p.tag(BOOL, p.jsonBool()));
        p.rule("gemma4-null", p.tag(NULL, p.jsonNull()));
        p.rule("gemma4-number", p.tag(NUMBER, p.jsonNumber()));
        // Keys are bare in the template, but Gemma 4 occasionally wraps them in quotes
        p.rule("gemma4-dict-key", p.tag(DICT_KEY, p.choice(
                stringDelim.plus(p.tag(DICT_KEY_NAME, p.until(stringDelim))).plus(stringDelim),
                p.literal("\"").plus(p.tag(DICT_KEY_NAME, p.chars("[^\"]", 1, -1))).plus(p.literal("\"")),
                p.literal("'").plus(p.tag(DICT_KEY_NAME, p.chars("[^']", 1, -1))).plus(p.literal("'")),
                p.tag(DICT_KEY_NAME, p.chars("[^:}]", 1, -1))).plus(p.literal(":"))));
        p.rule("gemma4-dict-kv", p.tag(DICT_KV, p.ref("gemma4-dict-key").plus(p.space()).plus(p.ref("gemma4-value"))));
        p.rule("gemma4-dict", () -> {
            Parser ws = p.space();
            Parser member = p.ref("gemma4-dict-kv");
            Parser members = p.sequence(member, p.zeroOrMore(p.sequence(p.literal(","), ws, member)));
            return p.tag(DICT, p.sequence(p.literal("{"), ws, p.choice(p.literal("}"), p.sequence(members, ws, p.literal("}")))));
        });
        p.rule("gemma4-array", () -> {
            Parser ws = p.space();
            Parser value = p.ref("gemma4-value");
            Parser elements = p.sequence(value, p.zeroOrMore(p.sequence(p.literal(","), ws, value)));
            return p.tag(ARRAY, p.sequence(p.literal("["), ws, p.choice(p.literal("]"), p.sequence(elements, ws, p.literal("]")))));
        });
        p.rule("gemma4-value", () -> p.choice(p.ref("gemma4-string"), p.ref("gemma4-dict"), p.ref("gemma4-array"),
                p.ref("gemma4-number"), p.ref("gemma4-bool"), p.ref("gemma4-null")));
    }
    
    /** The subset of JSON schemas that Gemma 4's value syntax can enforce: the properties */
    private static final class SchemaParser {
        private final ChatPegBuilder p;
        private final String root;
        private int depth;
        private final Map<JsonSchema.Node, String> refs = new IdentityHashMap<>();
        
        SchemaParser(ChatPegBuilder p, String root) {
            this.p = p;
            this.root = root;
        }
        
        Parser visit(JsonSchema.Node node) {
            return visit(node, root);
        }
        
        private Parser visit(JsonSchema.Node node, String name) {
            if (++depth > RECURSIVE_LIMIT) {
                throw new IllegalArgumentException("JSON schema is nested more than " + RECURSIVE_LIMIT + " levels deep");
            }
            try {
                return switch (node.kind) {
                    case REF -> visitRef(node);
                    case ANY_OF -> visitAnyOf(node, name);
                    case ALL_OF -> node.children.size() == 1 ? visit(node.children.getFirst(), name) : p.ref("gemma4-value");
                    case ARRAY -> visitArray(node, name);
                    case TUPLE -> visitTuple(node, name);
                    case OBJECT -> visitObject(node, name);
                    default -> p.ref("gemma4-value");
                };
            } finally {
                depth--;
            }
        }
        
        /** Whether a schema has a shape of its own, as opposed to accepting any value */
        private static boolean shaped(JsonSchema.Node node) {
            return switch (node.kind) {
                case REF -> node.target != null;
                case ANY_OF -> node.children.stream().anyMatch(SchemaParser::shaped);
                case ALL_OF -> node.children.size() == 1 && shaped(node.children.getFirst());
                case ARRAY, TUPLE, OBJECT -> true;
                default -> false;
            };
        }
        
        /** The template writes keys bare. Models keep that for identifiers and quote anything else */
        private Parser key(String key) {
            boolean identifier = !key.isEmpty() && !isDigit(key.charAt(0));
            for (byte c : key.getBytes(java.nio.charset.StandardCharsets.UTF_8)) {
                if (!isAlnum(c) && c != '_') identifier = false;
            }
            if (identifier) return p.tag(DICT_KEY, name(key).plus(p.literal(":")));
            Parser alts = p.choice();
            if (!key.isEmpty() && key.indexOf(':') < 0 && key.indexOf('}') < 0 && "'\"<".indexOf(key.charAt(0)) < 0) {
                // the key is unambiguous
                alts = alts.or(name(key));
            }
            // Gemma 4 may write keys in its string delimiters or quotes
            alts = alts.or(p.token("<|\"|>").plus(name(key)).plus(p.token("<|\"|>")));
            if (key.indexOf('\'') < 0) alts = alts.or(p.literal("'").plus(name(key)).plus(p.literal("'")));
            if (key.indexOf('"') < 0) alts = alts.or(p.literal("\"").plus(name(key)).plus(p.literal("\"")));
            return p.tag(DICT_KEY, alts.plus(p.literal(":")));
        }
        
        private Parser name(String key) {
            return p.tag(DICT_KEY_NAME, p.literal(key));
        }
        
        private static boolean isDigit(char c) {
            return c >= '0' && c <= '9';
        }
        
        private static boolean isAlnum(byte c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        }
        
        private Parser visitRef(JsonSchema.Node ref) {
            if (ref.target == null) return p.ref("gemma4-value");
            String known = refs.get(ref.target);
            if (known != null) return p.ref(known);
            // A target reached from several places gets one rule, named by the order it was first seen
            String rule = root + "-ref-" + refs.size();
            refs.put(ref.target, rule);
            return p.rule(rule, () -> visit(ref.target, rule + "-value"));
        }
        
        /** Shaped alternatives are tried first, then anything else collapses into one generic value */
        private Parser visitAnyOf(JsonSchema.Node node, String name) {
            if (!shaped(node)) return p.ref("gemma4-value");
            if (node.children.size() == 1) return visit(node.children.getFirst(), name);
            Parser alts = p.choice();
            boolean loose = false;
            for (int i = 0; i < node.children.size(); i++) {
                if (shaped(node.children.get(i))) alts = alts.or(visit(node.children.get(i), name + "-" + i));
                else loose = true;
            }
            if (loose) alts = alts.or(p.ref("gemma4-value"));
            return p.rule(name, alts);
        }
        
        private Parser visitArray(JsonSchema.Node node, String name) {
            Parser ws = p.space();
            Parser item = node.items != null && shaped(node.items) ? visit(node.items, name + "-item") : p.ref("gemma4-value");
            Parser elements = item.plus(p.zeroOrMore(p.literal(",").plus(ws).plus(item)));
            return p.rule(name, p.tag(ARRAY, p.literal("[").plus(ws).plus(p.literal("]").or(elements.plus(ws).plus(p.literal("]"))))));
        }
        
        private Parser visitTuple(JsonSchema.Node node, String name) {
            Parser ws = p.space();
            Parser items = p.sequence();
            for (int i = 0; i < node.children.size(); i++) {
                if (i > 0) items = items.plus(p.literal(",")).plus(ws);
                items = items.plus(visit(node.children.get(i), name + "-" + i));
            }
            return p.rule(name, p.tag(ARRAY, p.literal("[").plus(ws).plus(items).plus(ws).plus(p.literal("]"))));
        }
        
        private Parser visitObject(JsonSchema.Node node, String name) {
            Parser ws = p.space();
            // The Gemma 4 template sorts properties, so the rules need to match
            List<JsonSchema.Property> props = new ArrayList<>(node.properties);
            props.sort((a, b) -> lower(a.name()).compareTo(lower(b.name())));
            
            if (props.isEmpty()) {
                if (node.additionalProperties != null) return p.ref("gemma4-dict");
                return p.rule(name, p.tag(DICT, p.literal("{").plus(ws).plus(p.literal("}"))));
            }
            
            Parser rest = null;
            Parser first = null;
            if (node.additionalProperties != null) {
                Parser kv = p.ref("gemma4-dict-kv");
                rest = p.zeroOrMore(p.literal(",").plus(ws).plus(kv));
                first = p.optional(kv.plus(rest));
            }
            for (int i = props.size() - 1; i >= 0; i--) {
                JsonSchema.Property prop = props.get(i);
                Parser kv = p.tag(DICT_KV, key(prop.name()).plus(ws).plus(visit(prop.schema(), name + "-" + i)));
                Parser restI = thenRest(p.literal(",").plus(ws).plus(kv), rest);
                Parser firstI = thenRest(kv, rest);
                if (!prop.required()) {
                    restI = thenRest(p.optional(p.literal(",").plus(ws).plus(kv)), rest);
                    firstI = first != null ? firstI.or(first) : p.optional(firstI);
                }
                if (i > 0) rest = p.rule(name + "-rest-" + i, restI);
                first = firstI;
            }
            return p.rule(name, p.tag(DICT, p.literal("{").plus(ws).plus(first).plus(ws).plus(p.literal("}"))));
        }
        
        private static Parser thenRest(Parser parser, Parser rest) {
            return rest != null ? parser.plus(rest) : parser;
        }
        
        /** Lower case of ASCII letters, byte by byte as C's tolower, so the order is that of the UTF-8 bytes */
        private static String lower(String s) {
            StringBuilder out = new StringBuilder();
            for (byte b : s.getBytes(java.nio.charset.StandardCharsets.UTF_8)) {
                int c = b & 0xFF;
                if (c >= 'A' && c <= 'Z') c += 32;
                out.append((char) c);
            }
            return out.toString();
        }
    }
    
    @Override
    Params init(Renderer tmpl, ChatTemplate.GenerationParams inputs) {
        Params data = new Params();
        data.prompt = new ArrayList<>(tmpl.apply(inputs));
        data.generationPrompt = tmpl.generationPrompt(inputs);
        
        if (inputs.addGenerationPrompt && text(data.prompt).endsWith("<turn|>\n")) {
            // The template does not add the model's next turn after content and a tool call, which keeps
            // the model from starting its reasoning properly
            data.generationPrompt = "<|turn>model\n";
            data.append(data.generationPrompt);
        }
        
        data.mapper = Mapper::new;
        data.supportsThinking = true;
        data.thinkingStartTag = "<|channel>thought";
        // a tool call may start before the thought channel is closed
        data.thinkingEndTags = new ArrayList<>(List.of("<channel|>", "<|tool_call>"));
        data.preservedTokens = new ArrayList<>(List.of("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>"));
        
        if (inputs.hasContinuation()) {
            Message msg = inputs.continueMsg;
            data.generationPrompt = text(data.prompt).endsWith("<turn|>\n") ? "<|turn>model\n" : "";
            data.generationPrompt += "<|channel>thought\n" + msg.reasoningContent();
            if (inputs.continuation == ChatRequest.Continuation.CONTENT) data.generationPrompt += "<channel|>" + msg.renderContent("\n\n");
            data.append(data.generationPrompt);
        }
        
        boolean hasTools = hasTools(inputs.tools);
        boolean hasResponseFormat = inputs.jsonSchema instanceof Map<?, ?>;
        boolean includeGrammar = hasResponseFormat || (hasTools && !inputs.toolChoice.isNone());
        boolean extractReasoning = inputs.extractReasoning;
        
        data.parser = build(inputs, p -> {
            Parser start = p.rule("start", p.optional(p.token("<|turn>").plus(p.literal("model\n"))));
            Parser channelStart = p.token("<|channel>");
            Parser channelEnd = p.token("<channel|>");
            Parser thinkStart = channelStart.plus(p.literal("thought"));
            Parser toolCallStart = p.token("<|tool_call>");
            // the model may start a tool call before closing the thought channel
            Parser thinkEnd = channelEnd.or(p.peek(toolCallStart));
            
            if (extractReasoning) {
                p.rule("thought", thinkStart.plus(p.space()).plus(p.reasoning(p.until(channelEnd.or(toolCallStart)))).plus(thinkEnd));
            } else {
                p.rule("thought", p.content(thinkStart.plus(p.space()).plus(p.until(channelEnd.or(toolCallStart))).plus(thinkEnd)));
            }
            Parser consumeEmptyChannels = p.gbnf(p.zeroOrMore(channelStart.plus(p.negate(p.literal("thought")))), "");
            Parser thought = p.peek(channelStart).plus(consumeEmptyChannels).plus(p.ref("thought")).or(p.negate(channelStart));
            
            if (hasResponseFormat) {
                Parser responseFormat = p.literal("```json").then(p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema, false)))
                        .then(p.literal("```"));
                return start.plus(p.optional(thought)).plus(responseFormat);
            }
            
            if (hasTools && !inputs.toolChoice.isNone()) {
                valueRules(p);
                Parser[] toolChoice = {p.choice()};
                foreachFunction(inputs.tools, (toolIndex, tool) -> {
                    Map<String, Object> function = function(tool);
                    String name = string(function.get("name"));
                    // Arguments follow the parameter schema when it is an object, and are a generic dict otherwise
                    Parser args = p.ref("gemma4-dict");
                    try {
                        JsonSchema doc = JsonSchema.of(ChatPegBuilder.toolParameters(function));
                        if (doc.root.kind == JsonSchema.Kind.OBJECT) args = new SchemaParser(p, "tool-" + toolIndex + "-args").visit(doc.root);
                    } catch (IllegalArgumentException e) {
                        // the generic argument parser
                    }
                    toolChoice[0] = toolChoice[0].or(p.rule("tool-" + toolIndex, p.tool(p.sequence(
                            p.toolOpen(p.toolName(p.literal(name)).plus(p.peek(p.literal("{")))), p.toolArgs(args)))));
                });
                Parser toolCallRest = p.literal("call:").plus(toolChoice[0]).plus(p.token("<tool_call|>"));
                Parser toolCall = p.rule("tool-call", toolCallStart.plus(toolCallRest));
                Parser more = inputs.parallelToolCalls ? p.zeroOrMore(toolCall) : p.eps();
                Parser toolCalls = p.triggerRule("tool-calls", toolCallStart, toolCallRest.plus(more));
                if (inputs.toolChoice.isRequired()) return start.plus(thought).plus(toolCalls);
                
                Parser scanToToolcall = p.rule("scan-to-toolcall", p.until(toolCallStart));
                Parser content = p.rule("content", p.content(p.until(channelStart.or(channelEnd).or(toolCallStart))));
                Parser message = p.rule("message", thought.plus(content));
                return start.plus(p.zeroOrMore(message)).plus(scanToToolcall).plus(p.optional(toolCalls));
            }
            
            // Gemma 4 may write an extra <|channel>thought\n<channel|> at the end of the content, or a single
            // trailing <channel|>. Read the complete reasoning blocks, then stop at the first unmatched <channel|>.
            Parser content = p.rule("content", p.content(p.until(channelStart.or(channelEnd))));
            Parser message = p.rule("message", thought.plus(content));
            return start.plus(p.oneOrMore(message));
        });
        
        if (includeGrammar) {
            data.grammarLazy = false;
            data.buildGrammar(!(hasResponseFormat || (hasTools && inputs.toolChoice.isRequired())));
        }
        return data;
    }
    
    
    /** Reads the arguments from Gemma 4's value syntax (common_chat_peg_gemma4_mapper) */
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
                    int argsId = arena.findByTag(node, ChatPegBuilder.TOOL_ARGS);
                    if (nameId != AstArena.INVALID && argsId != AstArena.INVALID) {
                        AstNode nameNode = arena.get(nameId);
                        AstNode argsNode = arena.get(argsId);
                        if (!nameNode.partial()) {
                            ToolCallBuilder call = new ToolCallBuilder();
                            call.name = nameNode.text();
                            if (!argsNode.children().isEmpty()) call.arguments = toJson(arena, argsNode.children().getFirst());
                            toolCalls.add(call);
                        }
                    }
                }
                default -> {
                    for (int child : node.children()) visit(arena, child);
                }
            }
        }
        
        /** The nearest descendants with the tag, through the rules the parser wraps around them */
        private static void collect(AstArena arena, AstNode node, String tag, List<Integer> out) {
            for (int childId : node.children()) {
                AstNode child = arena.get(childId);
                if (child.tag().equals(tag)) out.add(childId);
                else collect(arena, child, tag, out);
            }
        }
        
        private static String toJson(AstArena arena, int id) {
            AstNode node = arena.get(id);
            if (node.text().isEmpty()) return "";
            String tag = node.tag();
            if (tag.equals(NUMBER) || tag.equals(BOOL) || tag.equals(NULL)) return node.text();
            if (tag.equals(STRING_CONTENT)) return escapeJsonStringInner(node.text());
            StringBuilder result = new StringBuilder();
            switch (tag) {
                case STRING -> {
                    result.append('"');
                    for (int child : node.children()) result.append(toJson(arena, child));
                    if (!node.partial()) result.append('"');
                }
                case ARRAY -> {
                    result.append('[');
                    for (int i = 0; i < node.children().size(); i++) {
                        if (i > 0) result.append(',');
                        result.append(toJson(arena, node.children().get(i)));
                    }
                    if (!node.partial()) result.append(']');
                }
                case DICT_KEY -> {
                    int nameId = arena.findByTag(node, DICT_KEY_NAME);
                    result.append('"');
                    if (nameId != AstArena.INVALID) result.append(escapeJsonStringInner(arena.get(nameId).text()));
                    if (!node.partial()) result.append("\":");
                }
                case DICT -> {
                    List<Integer> members = new ArrayList<>();
                    collect(arena, node, DICT_KV, members);
                    result.append('{');
                    for (int i = 0; i < members.size(); i++) {
                        if (i > 0) result.append(',');
                        result.append(toJson(arena, members.get(i)));
                    }
                    if (!node.partial()) result.append('}');
                }
                default -> {
                    // members, rules and other wrappers
                    for (int child : node.children()) result.append(toJson(arena, child));
                }
            }
            return result.toString();
        }
    }
}
