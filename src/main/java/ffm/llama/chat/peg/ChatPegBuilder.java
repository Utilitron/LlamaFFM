package ffm.llama.chat.peg;

import ffm.llama.chat.ToolChoice;
import ffm.llama.json.Json;

import java.util.*;
import java.util.function.BiConsumer;

/**
 * A {@link PegBuilder} with the tags that the {@link ChatPegMapper} turns into a message, and the tool call formats
 * many models share. A port of llama.cpp's {@code common_chat_peg_builder}.
 * <p>
 * Tools are in the OpenAI format, as read by {@link Json#parse}: a list of
 * {@code {"type": "function", "function": {"name": ..., "parameters": ...}}}.
 */
public class ChatPegBuilder extends PegBuilder {
    
    public static final String REASONING_BLOCK = "reasoning-block";
    public static final String REASONING = "reasoning";
    public static final String CONTENT = "content";
    public static final String TOOL = "tool";
    public static final String TOOL_OPEN = "tool-open";
    public static final String TOOL_CLOSE = "tool-close";
    public static final String TOOL_ID = "tool-id";
    public static final String TOOL_NAME = "tool-name";
    public static final String TOOL_ARGS = "tool-args";
    public static final String TOOL_ARG = "tool-arg";
    public static final String TOOL_ARG_OPEN = "tool-arg-open";
    public static final String TOOL_ARG_CLOSE = "tool-arg-close";
    public static final String TOOL_ARG_NAME = "tool-arg-name";
    public static final String TOOL_ARG_VALUE = "tool-arg-value";
    /** A value the schema declares a string, which is never read as JSON */
    public static final String TOOL_ARG_STRING_VALUE = "tool-arg-string-value";
    
    /** {@link #permute} with more parsers than this is a sequence */
    public static final int MAX_PERMUTE = 6;
    
    public ChatPegBuilder() {}
    
    public ChatPegBuilder(PegTokens tokens) {
        super(tokens);
    }
    
    /** Build a parser with a fresh builder */
    public static PegArena build(PegTokens tokens, java.util.function.Function<ChatPegBuilder, Parser> fn) {
        ChatPegBuilder builder = new ChatPegBuilder(tokens);
        builder.setRoot(fn.apply(builder));
        return builder.build();
    }
    
    public Parser reasoningBlock(Parser p) { return tag(REASONING_BLOCK, p); }
    
    public Parser reasoning(Parser p) { return tag(REASONING, p); }
    
    public Parser content(Parser p) { return tag(CONTENT, p); }
    
    public Parser tool(Parser p) { return tag(TOOL, p); }
    
    public Parser toolOpen(Parser p) { return atomic(tag(TOOL_OPEN, p)); }
    
    public Parser toolClose(Parser p) { return atomic(tag(TOOL_CLOSE, p)); }
    
    public Parser toolId(Parser p) { return atomic(tag(TOOL_ID, p)); }
    
    public Parser toolName(Parser p) { return atomic(tag(TOOL_NAME, p)); }
    
    public Parser toolArgs(Parser p) { return tag(TOOL_ARGS, p); }
    
    public Parser toolArg(Parser p) { return tag(TOOL_ARG, p); }
    
    public Parser toolArgOpen(Parser p) { return atomic(tag(TOOL_ARG_OPEN, p)); }
    
    public Parser toolArgClose(Parser p) { return atomic(tag(TOOL_ARG_CLOSE, p)); }
    
    public Parser toolArgName(Parser p) { return atomic(tag(TOOL_ARG_NAME, p)); }
    
    public Parser toolArgValue(Parser p) { return tag(TOOL_ARG_VALUE, p); }
    
    public Parser toolArgStringValue(Parser p) { return tag(TOOL_ARG_STRING_VALUE, p); }
    
    public Parser toolArgJsonValue(Parser p) { return tag(TOOL_ARG_VALUE, p); }
    
    /** Any number of the parser, with content in between that does not start with the marker */
    public Parser tagWithSafeContent(String tagName, String marker, Parser p) {
        if (marker.isEmpty()) return zeroOrMore(choice(p, rule(tagName, content(any()))));
        Parser chunk = rule(tagName, content(negate(literal(marker)).plus(any()).plus(until(marker))));
        return zeroOrMore(choice(p, chunk));
    }
    
    /** Every parser exactly once, in any order */
    public Parser permute(String rulePrefix, List<Parser> parsers) {
        if (parsers.isEmpty()) return eps();
        if (parsers.size() == 1 || parsers.size() > MAX_PERMUTE) return sequence(parsers);
        return permutation(rulePrefix, parsers, (1 << parsers.size()) - 1, new HashMap<>());
    }
    
    /** The rule for the parsers whose bits are set in remaining, in any order */
    private Parser permutation(String rulePrefix, List<Parser> parsers, int remaining, Map<Integer, Parser> rules) {
        if (remaining == 0) return eps();
        Parser cached = rules.get(remaining);
        if (cached != null) return cached;
        Parser alternatives = choice();
        for (int i = 0; i < parsers.size(); i++) {
            int bit = 1 << i;
            if ((remaining & bit) != 0) alternatives = alternatives.or(parsers.get(i).plus(permutation(rulePrefix, parsers, remaining & ~bit, rules)));
        }
        Parser rule = rule(rulePrefix + "-" + remaining, alternatives);
        rules.put(remaining, rule);
        return rule;
    }
    
    /** The start of the string, up to the delimiter */
    public Parser prefix(String s, String delimiter) {
        if (s.isEmpty()) return eps();
        if (delimiter.isEmpty()) return literal(s);
        int at = s.indexOf(delimiter);
        return literal(at < 0 ? s : s.substring(0, at));
    }
    
    public Parser prefix(String s) {
        return prefix(s, "");
    }
    
    /** The tag, with the whitespace around it optional */
    public Parser optspace(String tag) {
        Parser parser = eps();
        int endOfPrefix = tag.length();
        int startOfSuffix = tag.length();
        for (int i = 0; i < tag.length(); i++) {
            if (!isSpace(tag.charAt(i))) {
                endOfPrefix = i;
                break;
            }
        }
        for (int i = tag.length(); i > 0; i--) {
            if (!isSpace(tag.charAt(i - 1))) {
                startOfSuffix = i;
                break;
            }
        }
        for (int i = 0; i < endOfPrefix; i++) parser = parser.plus(optional(literal(String.valueOf(tag.charAt(i)))));
        parser = parser.plus(literal(tag.substring(endOfPrefix, Math.max(endOfPrefix, startOfSuffix))));
        for (int i = startOfSuffix; i < tag.length(); i++) parser = parser.plus(optional(literal(String.valueOf(tag.charAt(i)))));
        return parser;
    }
    
    /** The whitespace of C's isspace, which llama.cpp's parsers use */
    public static boolean isSpace(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C;
    }
    
    // ============================================================================
    // TOOLS
    // ============================================================================
    
    @SuppressWarnings("unchecked")
    public static Map<String, Object> object(Object value) {
        return value instanceof Map<?, ?> ? (Map<String, Object>) value : Map.of();
    }
    
    /** A tool's parameter schema, or an object schema without properties when it has none */
    public static Map<String, Object> toolParameters(Map<String, Object> function) {
        Object params = function.get("parameters");
        if (params != null && params != Json.NULL && !(params instanceof Map<?, ?> map && map.isEmpty())) return object(params);
        Map<String, Object> empty = new LinkedHashMap<>();
        empty.put("type", "object");
        empty.put("properties", new LinkedHashMap<>());
        return empty;
    }
    
    static String toolName(Map<String, Object> tool) {
        return (String) object(tool.get("function")).get("name");
    }
    
    /** Call fn with the index and the definition of each tool the choice allows, keeping the tools' indices */
    public static void forEachTool(List<?> tools, ToolChoice choice, BiConsumer<Integer, Map<String, Object>> fn) {
        for (int i = 0; i < tools.size(); i++) {
            Map<String, Object> tool = object(tools.get(i));
            if (choice.allows(toolName(tool))) fn.accept(i, tool);
        }
    }
    
    private static Map<String, Object> properties(Map<String, Object> params) {
        return object(params.get("properties"));
    }
    
    /** Tool calls in tags, such as {@code <tool_call><function=name><param=key>value</param></function></tool_call>} */
    public Parser standardConstructedTools(Map<String, String> markers, List<?> tools, boolean parallelToolCalls, boolean forceToolCalls) {
        if (tools == null || tools.isEmpty()) return eps();
        String sectionStart = markers.getOrDefault("tool_call_start_marker", "<tool_call>");
        String sectionEnd = markers.getOrDefault("tool_call_end_marker", "</tool_call>");
        String funcOpener = markers.getOrDefault("function_opener", "<function=");
        String funcNameSuffix = markers.getOrDefault("function_name_suffix", ">");
        String funcCloser = markers.getOrDefault("function_closer", "</function>");
        String paramKeyPrefix = markers.getOrDefault("parameter_key_prefix", "<param=");
        String paramKeySuffix = markers.getOrDefault("parameter_key_suffix", ">");
        String paramCloser = markers.getOrDefault("parameter_closer", "</param>");
        
        Parser toolChoices = choice();
        for (int i = 0; i < tools.size(); i++) {
            Map<String, Object> toolDef = object(tools.get(i));
            if (!toolDef.containsKey("function")) continue;
            Map<String, Object> function = object(toolDef.get("function"));
            String name = (String) function.get("name");
            Map<String, Object> params = toolParameters(function);
            Parser args = eps();
            if (!properties(params).isEmpty()) {
                Parser argChoice = choice();
                for (String propName : properties(params).keySet()) {
                    Parser argName = choice(literal(propName), literal("\"" + propName + "\""), literal("'" + propName + "'"));
                    Parser argRule = toolArg(toolArgOpen(literal(paramKeyPrefix)).plus(toolArgName(argName))
                            .plus(literal(paramKeySuffix)).plus(toolArgValue(until(paramCloser)))
                            .plus(toolArgClose(literal(paramCloser))));
                    argChoice = argChoice.or(argRule);
                }
                args = zeroOrMore(argChoice.plus(space()));
            }
            Parser toolParser = tool(toolOpen(literal(funcOpener).plus(toolName(literal(name))).plus(literal(funcNameSuffix)))
                    .plus(space()).plus(toolArgs(args)).plus(space()).plus(toolClose(literal(funcCloser))));
            toolChoices = toolChoices.or(rule("tool-" + i, toolParser));
        }
        Parser section = parallelToolCalls
                ? triggerRule("tool-call", literal(sectionStart).plus(space()).plus(oneOrMore(toolChoices.plus(space()))).plus(literal(sectionEnd)))
                : triggerRule("tool-call", literal(sectionStart).plus(space()).plus(toolChoices).plus(space()).plus(literal(sectionEnd)));
        return forceToolCalls ? section : optional(section);
    }
    
    /** Python values plus JSON's true, false and null */
    private Parser pythonOrJsonValue() {
        return rule("python-or-json-value", () -> {
            Parser ws = space();
            Parser value = pythonOrJsonValue();
            Parser member = sequence(pythonString(), ws, literal(":"), ws, value);
            Parser members = sequence(member, zeroOrMore(sequence(ws, literal(","), ws, member)));
            Parser dict = rule("python-or-json-dict",
                    () -> sequence(literal("{"), ws, choice(literal("}"), sequence(members, ws, literal("}"))), ws));
            Parser elements = sequence(value, zeroOrMore(sequence(literal(","), ws, value)));
            Parser array = rule("python-or-json-array",
                    () -> sequence(literal("["), ws, choice(literal("]"), sequence(elements, ws, literal("]"))), ws));
            return choice(dict, array, pythonString(), pythonNumber(), pythonBool(), pythonNull(), jsonBool(), jsonNull());
        });
    }
    
    /**
     * Python-style calls, {@code [name(arg1="value1", arg2=123)]}
     *
     * @param allowUndeclared Also accept calls to names that are not tools, with any arguments
     */
    public Parser pythonStyleToolCalls(List<?> tools, boolean parallelToolCalls, boolean allowJsonLiterals, boolean allowUndeclared) {
        if (tools == null || tools.isEmpty()) return eps();
        Parser toolChoices = choice();
        for (int i = 0; i < tools.size(); i++) {
            Map<String, Object> toolDef = object(tools.get(i));
            if (!toolDef.containsKey("function")) continue;
            Map<String, Object> function = object(toolDef.get("function"));
            String name = (String) function.get("name");
            Map<String, Object> params = toolParameters(function);
            Parser args = eps();
            if (!properties(params).isEmpty()) {
                Parser argChoice = choice();
                for (Map.Entry<String, Object> el : properties(params).entrySet()) {
                    boolean isString = "string".equals(object(el.getValue()).get("type"));
                    // a quoted literal: normalizing the quotes keeps its escapes
                    Parser stringValue = toolArgValue(choice(
                            literal("\"").plus(stringContent('"')).plus(literal("\"")),
                            literal("'").plus(stringContent('\'')).plus(literal("'"))));
                    // llama.cpp makes a placeholder first, which keeps the parser ids the same
                    eps();
                    Parser argValue = isString ? stringValue : toolArgValue(allowJsonLiterals ? pythonOrJsonValue() : pythonValue());
                    Parser argRule = toolArg(toolArgOpen(toolArgName(literal(el.getKey())).plus(literal("=")))
                            .plus(argValue).plus(toolArgClose(eps())));
                    argChoice = argChoice.or(argRule);
                }
                args = argChoice.plus(zeroOrMore(literal(",").plus(space()).plus(argChoice)));
            }
            Parser toolParser = tool(toolOpen(toolName(literal(name)).plus(literal("(")))
                    .plus(space()).plus(toolArgs(args)).plus(space()).plus(toolClose(literal(")"))));
            toolChoices = toolChoices.or(rule("tool-" + i, toolParser));
        }
        // last, so declared tools win
        if (allowUndeclared) {
            Parser ident = rule("tool-undeclared-ident", chars("[a-zA-Z_]", 1, 1).plus(chars("[a-zA-Z0-9_.]", 0, -1)));
            Parser value = toolArgValue(allowJsonLiterals ? pythonOrJsonValue() : pythonValue());
            Parser arg = toolArg(toolArgOpen(toolArgName(ident).plus(literal("="))).plus(value).plus(toolArgClose(eps())));
            Parser args = optional(arg.plus(zeroOrMore(literal(",").plus(space()).plus(arg))));
            toolChoices = toolChoices.or(rule("tool-undeclared", tool(toolOpen(toolName(ident).plus(literal("(")))
                    .plus(space()).plus(toolArgs(args)).plus(space()).plus(toolClose(literal(")"))))));
        }
        if (parallelToolCalls) {
            return literal("[").plus(space()).plus(toolChoices).plus(zeroOrMore(literal(",").plus(space()).plus(toolChoices)))
                    .plus(space()).plus("]");
        }
        return literal("[").plus(space()).plus(toolChoices).plus(space()).plus("]");
    }
    
    /** A dotted key such as {@code function.name}, as its prefix, or empty, and its field */
    private static String[] keySpec(String key) {
        int dot = key.indexOf('.');
        if (dot < 0) return new String[] {"", key};
        return new String[] {key.substring(0, dot), key.substring(dot + 1)};
    }
    
    private Parser idField(String key) {
        return atomic(literal("\"" + key + "\"").plus(space()).plus(literal(":")).plus(space())
                .plus(choice(literal("\"").plus(toolId(stringContent('"'))).plus(literal("\"")), toolId(jsonNumber()))));
    }
    
    private Parser stringIdField(String key) {
        return atomic(literal("\"" + key + "\"").plus(space()).plus(literal(":")).plus(space())
                .plus(literal("\"")).plus(toolId(stringContent('"'))).plus(literal("\"")));
    }
    
    private Parser argsSchema(int i, Map<String, Object> params) {
        return toolArgs(schema(json(), "tool-" + i + "-schema", params, false));
    }
    
    /** {@code {"function_name": {...}}} */
    private Parser jsonToolsFunctionIsKey(List<?> tools, ToolChoice choice, String argsKey, String effectiveArgsKey,
                                          String callIdKey, String genCallIdKey) {
        Parser[] toolChoices = {choice()};
        forEachTool(tools, choice, (i, toolDef) -> {
            Map<String, Object> function = object(toolDef.get("function"));
            String name = (String) function.get("name");
            Map<String, Object> params = toolParameters(function);
            List<Parser> innerFields = new ArrayList<>();
            if (!callIdKey.isEmpty()) innerFields.add(optional(stringIdField(callIdKey).plus(space()).plus(optional(literal(",").plus(space())))));
            if (!genCallIdKey.isEmpty()) innerFields.add(optional(idField(genCallIdKey).plus(space()).plus(optional(literal(",").plus(space())))));
            // placeholders in llama.cpp, which keep the parser ids the same
            eps();
            Parser argsParser = argsKey.isEmpty() ? argsSchema(i, params)
                    : literal("\"" + effectiveArgsKey + "\"").plus(space()).plus(literal(":")).plus(space()).plus(argsSchema(i, params));
            innerFields.add(argsParser);
            eps();
            Parser inner;
            if (argsKey.isEmpty() && innerFields.size() == 1) {
                inner = innerFields.get(0);
            } else {
                inner = literal("{").plus(space());
                for (int f = 0; f < innerFields.size(); f++) {
                    inner = inner.plus(innerFields.get(f));
                    if (f < innerFields.size() - 1) inner = inner.plus(space());
                }
                inner = inner.plus(space()).plus(literal("}"));
            }
            Parser toolParser = tool(toolOpen(literal("{")).plus(space()).plus(literal("\"")).plus(toolName(literal(name))).plus(literal("\""))
                    .plus(space()).plus(literal(":")).plus(space()).plus(inner).plus(space()).plus(toolClose(literal("}"))));
            toolChoices[0] = toolChoices[0].or(rule("tool-" + i, toolParser));
        });
        return toolChoices[0];
    }
    
    /** Keys with a dot, such as {@code function.name} */
    private Parser jsonToolsNestedKeys(List<?> tools, ToolChoice choice, String effectiveNameKey, String effectiveArgsKey,
                                       String callIdKey, String genCallIdKey) {
        Parser[] toolChoices = {choice()};
        String[] nameSpec = keySpec(effectiveNameKey);
        String[] argsSpec = keySpec(effectiveArgsKey);
        String nestedPrefix = !nameSpec[0].isEmpty() ? nameSpec[0] : argsSpec[0];
        String nestedNameField = !nameSpec[0].isEmpty() ? nameSpec[1] : effectiveNameKey;
        String nestedArgsField = !argsSpec[0].isEmpty() ? argsSpec[1] : effectiveArgsKey;
        forEachTool(tools, choice, (i, toolDef) -> {
            Map<String, Object> function = object(toolDef.get("function"));
            String name = (String) function.get("name");
            Map<String, Object> params = toolParameters(function);
            Parser nestedName = literal("\"" + nestedNameField + "\"").plus(space()).plus(literal(":")).plus(space())
                    .plus(atomic(literal("\"").plus(toolName(literal(name))).plus(literal("\""))));
            Parser nestedArgs = literal("\"" + nestedArgsField + "\"").plus(space()).plus(literal(":")).plus(space()).plus(argsSchema(i, params));
            Parser nestedObject = literal("{").plus(space()).plus(nestedName).plus(space()).plus(literal(",")).plus(space())
                    .plus(nestedArgs).plus(space()).plus(literal("}"));
            Parser body = toolOpen(literal("{")).plus(space());
            if (!callIdKey.isEmpty() && keySpec(callIdKey)[0].isEmpty()) {
                body = body.plus(optional(stringIdField(callIdKey).plus(space()).plus(literal(",")).plus(space())));
            }
            if (!genCallIdKey.isEmpty() && keySpec(genCallIdKey)[0].isEmpty()) {
                body = body.plus(optional(idField(genCallIdKey).plus(space()).plus(literal(",")).plus(space())));
            }
            Parser nestedField = literal("\"" + nestedPrefix + "\"").plus(space()).plus(literal(":")).plus(space()).plus(nestedObject);
            body = body.plus(nestedField).plus(space()).plus(toolClose(literal("}")));
            toolChoices[0] = toolChoices[0].or(rule("tool-" + i, tool(body)));
        });
        return toolChoices[0];
    }
    
    /** Flat keys, with optional id fields, in the order of {@code parametersOrder} */
    private Parser jsonToolsFlatKeys(List<?> tools, ToolChoice choice, String effectiveNameKey, String effectiveArgsKey,
                                     String callIdKey, String genCallIdKey, List<String> parametersOrder, boolean acceptOpenaiWrapper) {
        Parser[] toolChoices = {choice()};
        Parser nameKeyParser = literal("\"" + effectiveNameKey + "\"");
        Parser argsKeyParser = literal("\"" + effectiveArgsKey + "\"");
        forEachTool(tools, choice, (i, toolDef) -> {
            Map<String, Object> function = object(toolDef.get("function"));
            String name = (String) function.get("name");
            Map<String, Object> params = toolParameters(function);
            Parser toolName = nameKeyParser.plus(space()).plus(literal(":")).plus(space())
                    .plus(atomic(literal("\"").plus(toolName(literal(name))).plus(literal("\""))));
            Parser toolArgs = argsKeyParser.plus(space()).plus(literal(":")).plus(space()).plus(argsSchema(i, params));
            // llama.cpp makes placeholders for the id fields, which keeps the parser ids the same
            Parser idPlaceholder = eps();
            Parser genIdPlaceholder = eps();
            record Field(Parser parser, String key) {}
            List<Field> fields = new ArrayList<>();
            fields.add(new Field(toolName, effectiveNameKey));
            fields.add(new Field(toolArgs, effectiveArgsKey));
            Parser idParser = callIdKey.isEmpty() ? idPlaceholder : idField(callIdKey);
            Parser genIdParser = genCallIdKey.isEmpty() ? genIdPlaceholder : idField(genCallIdKey);
            if (!callIdKey.isEmpty()) fields.add(new Field(optional(idParser), callIdKey));
            if (!genCallIdKey.isEmpty()) fields.add(new Field(optional(genIdParser), genCallIdKey));
            fields.sort(Comparator.comparingInt(f -> {
                int at = parametersOrder.indexOf(f.key());
                return at < 0 ? parametersOrder.size() : at;
            }));
            Parser typeField = eps();
            if (acceptOpenaiWrapper) {
                typeField = optional(literal("\"type\"").plus(space()).plus(literal(":")).plus(space())
                        .plus(literal("\"function\"")).plus(space()).plus(literal(",")).plus(space()));
            }
            Parser body = toolOpen(literal("{")).plus(space()).plus(typeField);
            for (int f = 0; f < fields.size(); f++) {
                body = body.plus(fields.get(f).parser());
                if (f < fields.size() - 1) body = body.plus(space()).plus(literal(",")).plus(space());
            }
            body = body.plus(space()).plus(toolClose(literal("}")));
            toolChoices[0] = toolChoices[0].or(rule("tool-" + i, tool(body)));
        });
        return toolChoices[0];
    }
    
    /** The options of {@link #standardJsonTools}, with llama.cpp's defaults */
    public static final class JsonToolsOptions {
        /** Empty accepts {@code name}. A dot reads a nested key, such as {@code function.name} */
        public String nameKey = "";
        /** Empty accepts {@code arguments} */
        public String argsKey = "";
        /** The calls are in a JSON array */
        public boolean arrayWrapped;
        /** The function's name is the key, as in {@code {"name": {...}}} */
        public boolean functionIsKey;
        /** The key of a string call id */
        public String callIdKey = "";
        /** The key of a generated call id, a string or a number */
        public String genCallIdKey = "";
        /** The order of the fields */
        public List<String> parametersOrder = List.of();
        /** Accept a leading {@code "type": "function"} field */
        public boolean acceptOpenaiWrapper;
        public ToolChoice toolChoice = ToolChoice.AUTO;
    }
    
    /** JSON tool calls between the section markers */
    public Parser standardJsonTools(String sectionStart, String sectionEnd, List<?> tools, boolean parallelToolCalls,
                                    boolean forceToolCalls, JsonToolsOptions options) {
        if (tools == null || tools.isEmpty()) return eps();
        String effectiveNameKey = options.nameKey.isEmpty() ? "name" : options.nameKey;
        String effectiveArgsKey = options.argsKey.isEmpty() ? "arguments" : options.argsKey;
        // a placeholder in llama.cpp, which keeps the parser ids the same
        eps();
        Parser toolChoices;
        if (options.functionIsKey) {
            toolChoices = jsonToolsFunctionIsKey(tools, options.toolChoice, options.argsKey, effectiveArgsKey, options.callIdKey, options.genCallIdKey);
        } else if (!keySpec(effectiveNameKey)[0].isEmpty() || !keySpec(effectiveArgsKey)[0].isEmpty()) {
            toolChoices = jsonToolsNestedKeys(tools, options.toolChoice, effectiveNameKey, effectiveArgsKey, options.callIdKey, options.genCallIdKey);
        } else {
            toolChoices = jsonToolsFlatKeys(tools, options.toolChoice, effectiveNameKey, effectiveArgsKey, options.callIdKey,
                    options.genCallIdKey, options.parametersOrder, options.acceptOpenaiWrapper);
        }
        Parser toolCalls = toolChoices;
        if (parallelToolCalls) toolCalls = toolCalls.plus(zeroOrMore(space().plus(literal(",")).plus(space()).plus(toolChoices)));
        if (options.arrayWrapped) toolCalls = literal("[").plus(space()).plus(toolCalls).plus(space()).plus(literal("]"));
        Parser section = triggerRule("tool-call", literal(sectionStart).plus(space()).plus(toolCalls).plus(space()).plus(literal(sectionEnd)));
        return forceToolCalls ? section : optional(section);
    }
}
