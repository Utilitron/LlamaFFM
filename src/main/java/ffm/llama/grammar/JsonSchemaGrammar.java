package ffm.llama.grammar;

import ffm.llama.grammar.JsonSchema.Kind;
import ffm.llama.grammar.JsonSchema.Node;
import ffm.llama.json.Json;

import java.util.*;

/**
 * Turns a JSON schema into a GBNF grammar, so that a model can only write JSON that matches it. A port of llama.cpp's
 * {@code common/json-schema-to-grammar.cpp}, which gives the same grammars.
 * <p>
 * It supports types, {@code properties}, {@code required}, {@code additionalProperties}, {@code items},
 * {@code prefixItems}, {@code minItems}, {@code maxItems}, {@code enum}, {@code const}, {@code anyOf},
 * {@code oneOf}, {@code allOf}, {@code $ref} into the same document, {@code minimum} and {@code maximum} of
 * integers, {@code minLength}, {@code maxLength}, anchored {@code pattern}s and the formats {@code date},
 * {@code time}, {@code date-time} and {@code uuid}.
 */
public final class JsonSchemaGrammar {
    
    private static final String SPACE_RULE = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";
    
    private record BuiltinRule(String content, List<String> deps) {}
    
    private static final Map<String, BuiltinRule> PRIMITIVE_RULES = Map.ofEntries(
            Map.entry("boolean", new BuiltinRule("(\"true\" | \"false\")", List.of())),
            Map.entry("decimal-part", new BuiltinRule("[0-9]{1,16}", List.of())),
            Map.entry("integral-part", new BuiltinRule("[0] | [1-9] [0-9]{0,15}", List.of())),
            Map.entry("number", new BuiltinRule("(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?",
                    List.of("integral-part", "decimal-part"))),
            Map.entry("integer", new BuiltinRule("(\"-\"? integral-part)", List.of("integral-part"))),
            Map.entry("value", new BuiltinRule("object | array | string | number | boolean | null",
                    List.of("object", "array", "string", "number", "boolean", "null"))),
            Map.entry("object", new BuiltinRule("\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"",
                    List.of("string", "value"))),
            Map.entry("array", new BuiltinRule("\"[\" space ( value (\",\" space value)* )? space \"]\"", List.of("value"))),
            Map.entry("uuid", new BuiltinRule("\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", List.of())),
            Map.entry("char", new BuiltinRule("[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", List.of())),
            Map.entry("string", new BuiltinRule("\"\\\"\" char* \"\\\"\"", List.of("char"))),
            Map.entry("null", new BuiltinRule("\"null\"", List.of())));
    
    private static final Map<String, BuiltinRule> STRING_FORMAT_RULES = Map.of(
            "date", new BuiltinRule("[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", List.of()),
            "time", new BuiltinRule("([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", List.of()),
            "date-time", new BuiltinRule("date \"T\" time", List.of("date", "time")),
            "date-string", new BuiltinRule("\"\\\"\" date \"\\\"\"", List.of("date")),
            "time-string", new BuiltinRule("\"\\\"\" time \"\\\"\"", List.of("time")),
            "date-time-string", new BuiltinRule("\"\\\"\" date-time \"\\\"\"", List.of("date-time")));
    
    private static final String NON_LITERAL_SET = "|.()[]{}*+?^$";
    private static final String ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS = "^$.[]()|{}*+?";
    
    private final boolean dotAll;
    private Map<String, String> rules = new TreeMap<>();
    private final Set<String> refsBeingResolved = new HashSet<>();
    private final List<String> errors = new ArrayList<>();
    private final List<String> warnings = new ArrayList<>();
    private int depth;
    
    private JsonSchemaGrammar(boolean dotAll) {
        this.dotAll = dotAll;
        rules.put("space", SPACE_RULE);
    }
    
    /**
     * Make the grammar for a schema
     *
     * @param schema The schema as JSON text
     * @return The grammar, whose start rule is {@code root}
     * @throws IllegalArgumentException if the schema is invalid or uses what a grammar cannot express
     */
    public static String convert(String schema) {
        return convert(Json.parse(schema), null);
    }
    
    /**
     * @param schema   The schema as read by {@link Json#parse}
     * @param warnings Gets the parts of the schema that the grammar does not check, such as unsupported patterns. May be null
     */
    public static String convert(Object schema, List<String> warnings) {
        JsonSchema parsed;
        try {
            parsed = JsonSchema.of(schema);
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("JSON schema conversion failed:\n" + e.getMessage(), e);
        }
        JsonSchemaGrammar converter = new JsonSchemaGrammar(false);
        converter.visit(parsed.root, "");
        if (!converter.errors.isEmpty()) {
            throw new IllegalArgumentException("JSON schema conversion failed:\n" + String.join("\n", converter.errors));
        }
        if (warnings != null) warnings.addAll(converter.warnings);
        StringBuilder out = new StringBuilder();
        for (Map.Entry<String, String> rule : converter.rules.entrySet()) {
            out.append(rule.getKey()).append(" ::= ").append(rule.getValue()).append('\n');
        }
        return out.toString();
    }
    
    /** Adds rules to a grammar that {@link #build} makes */
    public interface Builder {
        /**
         * @return The rule's name, with a number added if another rule already has the name
         */
        String addRule(String name, String rule);
        
        /**
         * Add the rules for a schema, whose top rule gets the name, or {@code root} if the name is empty
         *
         * @return The top rule's name
         */
        String addSchema(String name, Node schema);
    }
    
    /**
     * Make a grammar from rules that the callback adds. A port of llama.cpp's {@code build_grammar}
     *
     * @throws IllegalArgumentException if a schema cannot be expressed as a grammar
     */
    public static String build(java.util.function.Consumer<Builder> callback) {
        JsonSchemaGrammar converter = new JsonSchemaGrammar(false);
        callback.accept(new Builder() {
            @Override
            public String addRule(String name, String rule) {
                return converter.addRule(name, rule);
            }
            
            @Override
            public String addSchema(String name, Node schema) {
                return converter.visit(schema, name.equals("root") ? "" : name);
            }
        });
        if (!converter.errors.isEmpty()) {
            throw new IllegalArgumentException("JSON schema conversion failed:\n" + String.join("\n", converter.errors));
        }
        StringBuilder out = new StringBuilder();
        for (Map.Entry<String, String> rule : converter.rules.entrySet()) {
            out.append(rule.getKey()).append(" ::= ").append(rule.getValue()).append('\n');
        }
        return out.toString();
    }
    
    // ============================================================================
    // HELPERS
    // ============================================================================
    
    private static final long NO_MIN = Long.MIN_VALUE;
    private static final long NO_MAX = Long.MAX_VALUE;
    private static final int UNBOUNDED = Integer.MAX_VALUE;
    
    static String buildRepetition(String itemRule, int minItems, int maxItems, String separatorRule) {
        if (minItems > maxItems) maxItems = minItems;
        boolean hasMax = maxItems != UNBOUNDED;
        if (maxItems == 0) return "";
        if (minItems == 0 && maxItems == 1) return itemRule + "?";
        if (separatorRule.isEmpty()) {
            if (minItems == 1 && !hasMax) return itemRule + "+";
            if (minItems == 0 && !hasMax) return itemRule + "*";
            return itemRule + "{" + minItems + "," + (hasMax ? String.valueOf(maxItems) : "") + "}";
        }
        String result = itemRule + " " + buildRepetition("(" + separatorRule + " " + itemRule + ")",
                minItems == 0 ? 0 : minItems - 1, hasMax ? maxItems - 1 : maxItems, "");
        if (minItems == 0) result = "(" + result + ")?";
        return result;
    }
    
    private static void digitRange(StringBuilder out, char from, char to) {
        out.append('[');
        if (from == to) out.append(from);
        else out.append(from).append('-').append(to);
        out.append(']');
    }
    
    private static void moreDigits(StringBuilder out, int minDigits, int maxDigits) {
        out.append("[0-9]");
        if (minDigits == maxDigits && minDigits == 1) return;
        out.append('{').append(minDigits);
        if (maxDigits != minDigits) {
            out.append(',');
            if (maxDigits != UNBOUNDED) out.append(maxDigits);
        }
        out.append('}');
    }
    
    private static void uniformRange(StringBuilder out, String from, String to) {
        int i = 0;
        while (i < from.length() && i < to.length() && from.charAt(i) == to.charAt(i)) i++;
        if (i > 0) out.append('"').append(from, 0, i).append('"');
        if (i < from.length() && i < to.length()) {
            if (i > 0) out.append(' ');
            int subLength = from.length() - i - 1;
            if (subLength > 0) {
                String fromSub = from.substring(i + 1);
                String toSub = to.substring(i + 1);
                String subZeros = "0".repeat(subLength);
                String subNines = "9".repeat(subLength);
                boolean toReached = false;
                out.append('(');
                if (fromSub.equals(subZeros)) {
                    digitRange(out, from.charAt(i), (char) (to.charAt(i) - 1));
                    out.append(' ');
                    moreDigits(out, subLength, subLength);
                } else {
                    out.append('[').append(from.charAt(i)).append("] ");
                    out.append('(');
                    uniformRange(out, fromSub, subNines);
                    out.append(')');
                    if (from.charAt(i) < to.charAt(i) - 1) {
                        out.append(" | ");
                        if (toSub.equals(subNines)) {
                            digitRange(out, (char) (from.charAt(i) + 1), to.charAt(i));
                            toReached = true;
                        } else {
                            digitRange(out, (char) (from.charAt(i) + 1), (char) (to.charAt(i) - 1));
                        }
                        out.append(' ');
                        moreDigits(out, subLength, subLength);
                    }
                }
                if (!toReached) {
                    out.append(" | ");
                    digitRange(out, to.charAt(i), to.charAt(i));
                    out.append(' ');
                    uniformRange(out, subZeros, toSub);
                }
                out.append(')');
            } else {
                out.append('[').append(from.charAt(i)).append('-').append(to.charAt(i)).append(']');
            }
        }
    }
    
    static void buildMinMaxInt(long minValue, long maxValue, StringBuilder out, int decimalsLeft, boolean topLevel) {
        boolean hasMin = minValue != NO_MIN;
        boolean hasMax = maxValue != NO_MAX;
        if (hasMin && hasMax) {
            if (minValue < 0 && maxValue < 0) {
                out.append("\"-\" (");
                buildMinMaxInt(-maxValue, -minValue, out, decimalsLeft, true);
                out.append(')');
                return;
            }
            if (minValue < 0) {
                out.append("\"-\" (");
                buildMinMaxInt(0, -minValue, out, decimalsLeft, true);
                out.append(") | ");
                minValue = 0;
            }
            String min = Long.toString(minValue);
            String max = Long.toString(maxValue);
            for (int digits = min.length(); digits < max.length(); digits++) {
                uniformRange(out, min, "9".repeat(digits));
                min = "1" + "0".repeat(digits);
                out.append(" | ");
            }
            uniformRange(out, min, max);
            return;
        }
        int lessDecimals = Math.max(decimalsLeft - 1, 1);
        if (hasMin) {
            if (minValue < 0) {
                out.append("\"-\" (");
                buildMinMaxInt(NO_MIN, -minValue, out, decimalsLeft, false);
                out.append(") | [0] | [1-9] ");
                moreDigits(out, 0, decimalsLeft - 1);
            } else if (minValue == 0) {
                if (topLevel) {
                    out.append("[0] | [1-9] ");
                    moreDigits(out, 0, lessDecimals);
                } else {
                    moreDigits(out, 1, decimalsLeft);
                }
            } else if (minValue <= 9) {
                char c = (char) ('0' + minValue);
                char rangeStart = topLevel ? '1' : '0';
                if (c > rangeStart) {
                    digitRange(out, rangeStart, (char) (c - 1));
                    out.append(' ');
                    moreDigits(out, 1, lessDecimals);
                    out.append(" | ");
                }
                digitRange(out, c, '9');
                out.append(' ');
                moreDigits(out, 0, lessDecimals);
            } else {
                String min = Long.toString(minValue);
                int length = min.length();
                char c = min.charAt(0);
                if (c > '1') {
                    digitRange(out, topLevel ? '1' : '0', (char) (c - 1));
                    out.append(' ');
                    moreDigits(out, length, lessDecimals);
                    out.append(" | ");
                }
                digitRange(out, c, c);
                out.append(" (");
                buildMinMaxInt(Long.parseLong(min.substring(1)), NO_MAX, out, lessDecimals, false);
                out.append(')');
                if (c < '9') {
                    out.append(" | ");
                    digitRange(out, (char) (c + 1), '9');
                    out.append(' ');
                    moreDigits(out, length - 1, lessDecimals);
                }
            }
            return;
        }
        if (hasMax) {
            if (maxValue >= 0) {
                if (topLevel) {
                    out.append("\"-\" [1-9] ");
                    moreDigits(out, 0, lessDecimals);
                    out.append(" | ");
                }
                buildMinMaxInt(0, maxValue, out, decimalsLeft, true);
            } else {
                out.append("\"-\" (");
                buildMinMaxInt(-maxValue, NO_MAX, out, decimalsLeft, false);
                out.append(')');
            }
            return;
        }
        throw new IllegalStateException("At least one of min_value or max_value must be set");
    }
    
    private static boolean isReservedName(String name) {
        return name.equals("root") || PRIMITIVE_RULES.containsKey(name) || STRING_FORMAT_RULES.containsKey(name);
    }
    
    /** Quote a literal for a grammar */
    public static String formatLiteral(String literal) {
        StringBuilder out = new StringBuilder("\"");
        for (int i = 0; i < literal.length(); i++) {
            char c = literal.charAt(i);
            switch (c) {
                case '\r' -> out.append("\\r");
                case '\n' -> out.append("\\n");
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                default -> out.append(c);
            }
        }
        return out.append('"').toString();
    }
    
    /** Replace each run of characters other than letters, digits and '-' with one '-' */
    public static String formatRuleName(String name) {
        StringBuilder out = new StringBuilder();
        boolean inInvalid = false;
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
                out.append(c);
                inInvalid = false;
            } else if (!inInvalid) {
                out.append('-');
                inInvalid = true;
            }
        }
        return out.toString();
    }
    
    private static int escapeLength(String pattern, int pos) {
        if (pos + 1 >= pattern.length() || pattern.charAt(pos) != '\\') return 0;
        int hexDigits;
        switch (pattern.charAt(pos + 1)) {
            case 'x' -> hexDigits = 2;
            case 'u' -> hexDigits = 4;
            case 'U' -> hexDigits = 8;
            // As parse_char() in llama.cpp's llama-grammar.cpp
            case 't', 'r', 'n', '\\', '"', '[', ']', '-' -> {
                return 2;
            }
            default -> {
                return 0;
            }
        }
        if (pos + 2 + hexDigits > pattern.length()) return 0;
        for (int i = pos + 2; i < pos + 2 + hexDigits; i++) {
            if (Character.digit(pattern.charAt(i), 16) < 0) return 0;
        }
        return 2 + hexDigits;
    }
    
    // ============================================================================
    // CONVERSION
    // ============================================================================
    
    private String addRule(String name, String rule) {
        String escaped = formatRuleName(name);
        if (!rules.containsKey(escaped) || rules.get(escaped).equals(rule)) {
            rules.put(escaped, rule);
            return escaped;
        }
        int i = 0;
        while (rules.containsKey(escaped + i) && !rules.get(escaped + i).equals(rule)) i++;
        String key = escaped + i;
        rules.put(key, rule);
        return key;
    }
    
    private String addPrimitive(String name, BuiltinRule rule) {
        String added = addRule(name, rule.content());
        for (String dependency : rule.deps()) {
            BuiltinRule dependencyRule = PRIMITIVE_RULES.get(dependency);
            if (dependencyRule == null) dependencyRule = STRING_FORMAT_RULES.get(dependency);
            if (dependencyRule == null) {
                errors.add("Rule " + dependency + " not known");
                continue;
            }
            if (!rules.containsKey(dependency)) addPrimitive(dependency, dependencyRule);
        }
        return added;
    }
    
    private String unionRule(String name, List<Node> alternatives) {
        List<String> result = new ArrayList<>();
        for (int i = 0; i < alternatives.size(); i++) {
            result.add(visit(alternatives.get(i), name + (name.isEmpty() ? "alternative-" : "-") + i));
        }
        return String.join(" | ", result);
    }
    
    /** A valid regular expression that a grammar cannot express */
    private static final class UnsupportedPattern extends RuntimeException {
        private static final long serialVersionUID = 1L;
        
        UnsupportedPattern(String message) { super(message); }
    }
    
    /** Not a valid regular expression */
    private static final class InvalidPattern extends RuntimeException {
        private static final long serialVersionUID = 1L;
        
        InvalidPattern(String message) { super(message); }
    }
    
    private String visitPattern(String pattern, String name) {
        Map<String, String> snapshot = new TreeMap<>(rules);
        try {
            return patternToRule(pattern, name);
        } catch (UnsupportedPattern e) {
            rules = snapshot;
            warnings.add("pattern " + pattern + " is not supported (" + e.getMessage() + "), accepting any string");
            return addRule(name, addPrimitive("string", PRIMITIVE_RULES.get("string")));
        } catch (InvalidPattern e) {
            rules = snapshot;
            errors.add("Invalid pattern " + pattern + ": " + e.getMessage());
            return "";
        }
    }
    
    /** A piece of a pattern, either literal text or a grammar expression */
    private record Piece(String text, boolean literal) {
        String rule() {
            return literal ? "\"" + text + "\"" : text;
        }
    }
    
    private final class PatternConverter {
        final String pattern;
        final String name;
        final Map<String, String> subRuleIds = new HashMap<>();
        int i = 0;
        int parenDepth = 0;
        
        PatternConverter(String pattern, String name) {
            this.pattern = pattern;
            this.name = name;
        }
        
        String dot() {
            return addRule("dot", dotAll ? "[\\U00000000-\\U0010FFFF]" : "[^\\x0A\\x0D]");
        }
        
        /** Join the sequence, merging consecutive literals */
        Piece join(List<Piece> sequence) {
            List<Piece> merged = new ArrayList<>();
            StringBuilder literal = new StringBuilder();
            for (Piece piece : sequence) {
                if (piece.literal()) {
                    literal.append(piece.text());
                } else {
                    if (!literal.isEmpty()) {
                        merged.add(new Piece(literal.toString(), true));
                        literal.setLength(0);
                    }
                    merged.add(piece);
                }
            }
            if (!literal.isEmpty()) merged.add(new Piece(literal.toString(), true));
            List<String> results = new ArrayList<>();
            for (Piece piece : merged) results.add(piece.rule());
            return new Piece(String.join(" ", results), false);
        }
        
        Piece transform() {
            List<Piece> sequence = new ArrayList<>();
            int length = pattern.length();
            while (i < length) {
                char c = pattern.charAt(i);
                if (c == '.') {
                    sequence.add(new Piece(dot(), false));
                    i++;
                } else if (c == '(') {
                    i++;
                    if (i < length && pattern.charAt(i) == '?') {
                        if (i + 1 < length && pattern.charAt(i + 1) == ':') {
                            // A non-capturing group is a plain group
                            i += 2;
                        } else {
                            throw new UnsupportedPattern("unsupported group syntax");
                        }
                    }
                    parenDepth++;
                    if (parenDepth > JsonSchema.RECURSIVE_LIMIT) throw new UnsupportedPattern("pattern nesting too deep");
                    sequence.add(new Piece("(" + transform().rule() + ")", false));
                } else if (c == ')') {
                    i++;
                    if (parenDepth == 0) throw new InvalidPattern("unbalanced parentheses");
                    parenDepth--;
                    return join(sequence);
                } else if (c == '^' || c == '$') {
                    throw new UnsupportedPattern("anchor inside the pattern");
                } else if (c == '[') {
                    StringBuilder brackets = new StringBuilder("[");
                    i++;
                    while (i < length && pattern.charAt(i) != ']') {
                        if (pattern.charAt(i) == '\\') {
                            int escape = escapeLength(pattern, i);
                            if (escape == 0) {
                                throw new UnsupportedPattern("unsupported escape in character class: " + pattern.substring(i, Math.min(i + 2, length)));
                            }
                            brackets.append(pattern, i, i + escape);
                            i += escape;
                        } else {
                            brackets.append(pattern.charAt(i++));
                        }
                    }
                    if (i >= length) throw new InvalidPattern("unterminated character class");
                    brackets.append(']');
                    i++;
                    sequence.add(new Piece(brackets.toString(), false));
                } else if (c == '|') {
                    sequence.add(new Piece("|", false));
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    if (sequence.isEmpty()) throw new InvalidPattern("nothing to repeat");
                    Piece last = sequence.removeLast();
                    sequence.add(new Piece(last.rule() + c, false));
                    i++;
                } else if (c == '{') {
                    StringBuilder braces = new StringBuilder("{");
                    i++;
                    while (i < length && pattern.charAt(i) != '}') braces.append(pattern.charAt(i++));
                    if (i >= length) throw new UnsupportedPattern("unterminated curly brackets");
                    braces.append('}');
                    i++;
                    String[] numbers = braces.substring(1, braces.length() - 1).split(",", -1);
                    int minTimes = 0;
                    int maxTimes = UNBOUNDED;
                    if (numbers.length != 1 && numbers.length != 2) throw new UnsupportedPattern("wrong number of values in curly brackets");
                    try {
                        if (numbers.length == 1) {
                            minTimes = maxTimes = parseInt(numbers[0]);
                        } else {
                            if (!numbers[0].isEmpty()) minTimes = parseInt(numbers[0]);
                            if (!numbers[1].isEmpty()) maxTimes = parseInt(numbers[1]);
                        }
                    } catch (NumberFormatException e) {
                        throw new UnsupportedPattern("invalid number in curly brackets");
                    }
                    if (sequence.isEmpty()) throw new InvalidPattern("nothing to repeat");
                    Piece last = sequence.removeLast();
                    String sub = last.text();
                    if (!last.literal()) {
                        String id = subRuleIds.get(sub);
                        if (id == null) {
                            id = addRule(name + "-" + (subRuleIds.size() + 1), sub);
                            subRuleIds.put(sub, id);
                        }
                        sub = id;
                    }
                    sequence.add(new Piece(buildRepetition(last.literal() ? "\"" + sub + "\"" : sub, minTimes, maxTimes, ""), false));
                } else {
                    StringBuilder literal = new StringBuilder();
                    while (i < length) {
                        char current = pattern.charAt(i);
                        if (current == '\\') {
                            if (i == length - 1) throw new InvalidPattern("trailing backslash");
                            char next = pattern.charAt(i + 1);
                            if (ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS.indexOf(next) >= 0) {
                                i++;
                                literal.append(pattern.charAt(i++));
                            } else {
                                int escape = escapeLength(pattern, i);
                                if (escape == 0) throw new UnsupportedPattern("unsupported escape: " + pattern.substring(i, i + 2));
                                literal.append(pattern, i, i + escape);
                                i += escape;
                            }
                        } else if (current == '"') {
                            literal.append("\\\"");
                            i++;
                        } else if (!isNonLiteral(current) && (i == length - 1 || literal.isEmpty()
                                || pattern.charAt(i + 1) == '.' || !isNonLiteral(pattern.charAt(i + 1)))) {
                            literal.append(current);
                            i++;
                        } else {
                            break;
                        }
                    }
                    // Nothing was read, for example a stray ']' or '}'
                    if (literal.isEmpty()) throw new UnsupportedPattern("unsupported character: " + c);
                    sequence.add(new Piece(literal.toString(), true));
                }
            }
            return join(sequence);
        }
        
        private static int parseInt(String text) {
            // As std::stoi, which skips leading spaces and reads a leading number
            String trimmed = text.stripLeading();
            int end = 0;
            if (end < trimmed.length() && (trimmed.charAt(end) == '+' || trimmed.charAt(end) == '-')) end++;
            while (end < trimmed.length() && Character.isDigit(trimmed.charAt(end))) end++;
            return Integer.parseInt(trimmed.substring(0, end));
        }
        
        private static boolean isNonLiteral(char c) {
            return NON_LITERAL_SET.indexOf(c) >= 0;
        }
    }
    
    private String patternToRule(String pattern, String name) {
        if (pattern.length() < 2 || pattern.charAt(0) != '^' || pattern.charAt(pattern.length() - 1) != '$') {
            throw new UnsupportedPattern("not anchored with '^' and '$'");
        }
        PatternConverter converter = new PatternConverter(pattern.substring(1, pattern.length() - 1), name);
        String rule = converter.transform().rule();
        if (converter.parenDepth != 0) throw new InvalidPattern("unbalanced parentheses");
        return addRule(name, "\"\\\"\" (" + rule + ") \"\\\"\"");
    }
    
    /** A trie of code points, for {@link #notStrings} */
    private static final class Trie {
        final TreeMap<Integer, Trie> children = new TreeMap<>();
        boolean end;
    }
    
    /** A rule that matches a JSON string that is none of these */
    private String notStrings(List<String> strings) {
        Trie root = new Trie();
        for (String text : strings) {
            Trie node = root;
            for (int codePoint : text.codePoints().toArray()) node = node.children.computeIfAbsent(codePoint, c -> new Trie());
            node.end = true;
        }
        String charRule = addPrimitive("char", PRIMITIVE_RULES.get("char"));
        StringBuilder out = new StringBuilder("[\"] ( ");
        notStrings(root, 0, charRule, out);
        out.append(" )");
        if (!root.end) out.append('?');
        out.append(" [\"]");
        return out.toString();
    }
    
    private static void notStrings(Trie node, int depth, String charRule, StringBuilder out) {
        if (depth >= JsonSchema.RECURSIVE_LIMIT) {
            throw new IllegalArgumentException("JSON schema property name is longer than " + JsonSchema.RECURSIVE_LIMIT + " chars");
        }
        StringBuilder rejects = new StringBuilder();
        boolean first = true;
        for (Map.Entry<Integer, Trie> child : node.children.entrySet()) {
            String c = Character.toString(child.getKey());
            rejects.append(c);
            if (!first) out.append(" | ");
            first = false;
            out.append('[').append(c).append(']');
            if (!child.getValue().children.isEmpty()) {
                out.append(" (");
                notStrings(child.getValue(), depth + 1, charRule, out);
                out.append(')');
            } else {
                out.append(' ').append(charRule).append('+');
            }
        }
        if (!node.children.isEmpty()) out.append(" | [^\"").append(rejects).append("] ").append(charRule).append('*');
    }
    
    private String resolveRef(Node schema) {
        int hash = schema.ref.indexOf('#');
        String fragment = hash >= 0 ? schema.ref.substring(hash + 1) : schema.ref;
        String refName = "ref" + formatRuleName(fragment);
        if (!rules.containsKey(refName) && !refsBeingResolved.contains(schema.ref)) {
            if (schema.target == null) {
                errors.add("Unresolved $ref " + schema.ref);
                return "";
            }
            refsBeingResolved.add(schema.ref);
            refName = visit(schema.target, refName);
            refsBeingResolved.remove(schema.ref);
        }
        return refName;
    }
    
    private record NamedSchema(String name, Node schema) {}
    
    private String objectRule(List<NamedSchema> properties, Set<String> required, String name, Node additionalProperties) {
        List<String> requiredProps = new ArrayList<>();
        List<String> optionalProps = new ArrayList<>();
        Map<String, String> kvRuleNames = new HashMap<>();
        List<String> propNames = new ArrayList<>();
        String prefix = name + (name.isEmpty() ? "" : "-");
        for (NamedSchema property : properties) {
            String propName = property.name();
            String propRuleName = visit(property.schema(), prefix + propName);
            kvRuleNames.put(propName, addRule(prefix + propName + "-kv",
                    formatLiteral(Json.quote(propName)) + " space \":\" space " + propRuleName));
            if (required.contains(propName)) requiredProps.add(propName);
            else optionalProps.add(propName);
            propNames.add(propName);
        }
        if (additionalProperties != null) {
            String subName = prefix + "additional";
            String valueRule = additionalProperties.kind != Kind.ANY ? visit(additionalProperties, subName + "-value")
                    : addPrimitive("value", PRIMITIVE_RULES.get("value"));
            String keyRule = propNames.isEmpty() ? addPrimitive("string", PRIMITIVE_RULES.get("string"))
                    : addRule(subName + "-k", notStrings(propNames));
            kvRuleNames.put("*", addRule(subName + "-kv", keyRule + " \":\" space " + valueRule));
            optionalProps.add("*");
        }
        if (requiredProps.isEmpty() && optionalProps.isEmpty()) return "\"{\" space \"}\"";
        
        StringBuilder rule = new StringBuilder("\"{\" space ");
        for (int i = 0; i < requiredProps.size(); i++) {
            if (i > 0) rule.append(" \",\" space ");
            rule.append(kvRuleNames.get(requiredProps.get(i)));
        }
        if (!optionalProps.isEmpty()) {
            rule.append(" (");
            if (!requiredProps.isEmpty()) rule.append(" \",\" space ( ");
            for (int i = 0; i < optionalProps.size(); i++) {
                if (i > 0) rule.append(" | ");
                rule.append(recursiveRefs(optionalProps.subList(i, optionalProps.size()), false, kvRuleNames, name));
            }
            if (!requiredProps.isEmpty()) rule.append(" )");
            rule.append(" )?");
        }
        rule.append(" space \"}\"");
        return rule.toString();
    }
    
    private String recursiveRefs(List<String> keys, boolean firstIsOptional, Map<String, String> kvRuleNames, String name) {
        if (keys.isEmpty()) return "";
        String key = keys.getFirst();
        String kvRuleName = kvRuleNames.get(key);
        String commaRef = "( \",\" space " + kvRuleName + " )";
        String result = firstIsOptional ? commaRef + (key.equals("*") ? "*" : "?")
                : kvRuleName + (key.equals("*") ? " " + commaRef + "*" : "");
        if (keys.size() > 1) {
            result += " " + addRule(name + (name.isEmpty() ? "" : "-") + key + "-rest",
                    recursiveRefs(keys.subList(1, keys.size()), true, kvRuleNames, name));
        }
        return result;
    }
    
    private static String constantRule(Object value) {
        return formatLiteral(Json.write(value));
    }
    
    private String visitPrimitive(String ruleName, String type) {
        return addPrimitive(ruleName.equals("root") ? "root" : type, PRIMITIVE_RULES.get(type));
    }
    
    private String visitAllOf(Node schema, String name, String ruleName) {
        Set<String> required = new HashSet<>();
        List<NamedSchema> properties = new ArrayList<>();
        // Sorted as the grammar text, like std::map
        Map<String, Integer> enumValues = new TreeMap<>(JsonSchemaGrammar::compareBytes);
        List<Node> leaves = new ArrayList<>();
        for (Node child : schema.children) {
            if (child.kind == Kind.ANY_OF) {
                for (Node alternative : child.children) addComponent(alternative, false, 0, required, properties, enumValues, leaves);
            } else {
                addComponent(child, true, 0, required, properties, enumValues, leaves);
            }
        }
        if (!enumValues.isEmpty()) {
            List<String> intersection = new ArrayList<>();
            for (Map.Entry<String, Integer> value : enumValues.entrySet()) {
                if (value.getValue() == schema.children.size()) intersection.add(value.getKey());
            }
            if (!intersection.isEmpty()) return addRule(ruleName, "(" + String.join(" | ", intersection) + ")");
        }
        if (properties.isEmpty() && !leaves.isEmpty()) {
            if (leaves.size() == 1) return visit(leaves.getFirst(), name);
            boolean allNumeric = true;
            boolean anyInteger = false;
            long low = NO_MIN;
            long high = NO_MAX;
            for (Node leaf : leaves) {
                if (leaf.kind == Kind.INTEGER) {
                    anyInteger = true;
                    low = Math.max(low, leaf.minimum);
                    high = Math.min(high, leaf.maximum);
                } else if (leaf.kind != Kind.NUMBER) {
                    allNumeric = false;
                }
            }
            if (allNumeric) {
                if (low > high) throw new IllegalArgumentException("allOf has an empty numeric range");
                if (anyInteger) {
                    Node merged = new Node(Kind.INTEGER);
                    merged.minimum = low;
                    merged.maximum = high;
                    return visit(merged, name);
                }
                return visit(leaves.getFirst(), name);
            }
        }
        return addRule(ruleName, objectRule(properties, required, name, null));
    }
    
    private static int compareBytes(String a, String b) {
        return Arrays.compareUnsigned(a.getBytes(java.nio.charset.StandardCharsets.UTF_8), b.getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }
    
    private void addComponent(Node component, boolean isRequired, int depth, Set<String> required, List<NamedSchema> properties,
                              Map<String, Integer> enumValues, List<Node> leaves) {
        if (depth >= JsonSchema.RECURSIVE_LIMIT) {
            throw new IllegalArgumentException("JSON schema is nested more than " + JsonSchema.RECURSIVE_LIMIT + " levels deep");
        }
        switch (component.kind) {
            case REF -> {
                if (component.target != null) addComponent(component.target, isRequired, depth + 1, required, properties, enumValues, leaves);
            }
            case OBJECT -> {
                for (JsonSchema.Property property : component.properties) {
                    properties.add(new NamedSchema(property.name(), property.schema()));
                    if (isRequired) required.add(property.name());
                }
            }
            case ENUM -> {
                for (Object value : component.values) enumValues.merge(constantRule(value), 1, Integer::sum);
            }
            default -> {
                // Direct children that are not structural are merged, anyOf alternatives are not. Empty schemas are skipped
                if (isRequired && component.kind != Kind.ANY) leaves.add(component);
            }
        }
    }
    
    private String visit(Node schema, String name) {
        if (++depth > JsonSchema.RECURSIVE_LIMIT) {
            throw new IllegalArgumentException("JSON schema is nested more than " + JsonSchema.RECURSIVE_LIMIT + " levels deep");
        }
        try {
            return visitNode(schema, name);
        } finally {
            depth--;
        }
    }
    
    private String visitNode(Node schema, String name) {
        String ruleName = isReservedName(name) ? name + "-" : name.isEmpty() ? "root" : name;
        String subName = name + (name.isEmpty() ? "" : "-");
        switch (schema.kind) {
            case REF:
                return addRule(ruleName, resolveRef(schema));
            case ANY_OF:
                return addRule(ruleName, unionRule(name, schema.children));
            case ALL_OF:
                return visitAllOf(schema, name, ruleName);
            case CONST:
                return addRule(ruleName, constantRule(schema.value));
            case ENUM: {
                List<String> values = new ArrayList<>();
                for (Object value : schema.values) values.add(constantRule(value));
                return addRule(ruleName, "(" + String.join(" | ", values) + ")");
            }
            case OBJECT: {
                if (schema.properties.isEmpty() && schema.additionalProperties != null && schema.additionalProperties.kind == Kind.ANY) {
                    return addRule(ruleName, addPrimitive("object", PRIMITIVE_RULES.get("object")));
                }
                List<NamedSchema> properties = new ArrayList<>();
                Set<String> required = new HashSet<>();
                for (JsonSchema.Property property : schema.properties) {
                    properties.add(new NamedSchema(property.name(), property.schema()));
                    if (property.required()) required.add(property.name());
                }
                return addRule(ruleName, objectRule(properties, required, name, schema.additionalProperties));
            }
            case TUPLE: {
                StringBuilder rule = new StringBuilder("\"[\" space ");
                for (int i = 0; i < schema.children.size(); i++) {
                    if (i > 0) rule.append(" \",\" space ");
                    rule.append(visit(schema.children.get(i), subName + "tuple-" + i));
                }
                rule.append(" space \"]\"");
                return addRule(ruleName, rule.toString());
            }
            case ARRAY: {
                if (schema.items.kind == Kind.ANY && schema.minItems == 0 && schema.maxItems < 0) return visitPrimitive(ruleName, "array");
                String itemRuleName = visit(schema.items, subName + "item");
                int maxItems = schema.maxItems < 0 ? UNBOUNDED : schema.maxItems;
                return addRule(ruleName, "\"[\" space " + buildRepetition(itemRuleName, schema.minItems, maxItems, "\",\" space") + " space \"]\"");
            }
            case STRING: {
                if (!schema.pattern.isEmpty()) return visitPattern(schema.pattern, ruleName);
                if (schema.format == JsonSchema.Format.UUID) return visitPrimitive(ruleName, "uuid");
                if (schema.format != JsonSchema.Format.NONE) {
                    String primitive = switch (schema.format) {
                        case DATE -> "date";
                        case TIME -> "time";
                        default -> "date-time";
                    } + "-string";
                    return addRule(ruleName, addPrimitive(primitive, STRING_FORMAT_RULES.get(primitive)));
                }
                if (schema.minLength > 0 || schema.maxLength >= 0) {
                    String charRule = addPrimitive("char", PRIMITIVE_RULES.get("char"));
                    int maxLength = schema.maxLength < 0 ? UNBOUNDED : schema.maxLength;
                    return addRule(ruleName, "\"\\\"\" " + buildRepetition(charRule, schema.minLength, maxLength, "") + " \"\\\"\"");
                }
                return visitPrimitive(ruleName, "string");
            }
            case INTEGER: {
                if (schema.minimum == NO_MIN && schema.maximum == NO_MAX) return visitPrimitive(ruleName, "integer");
                StringBuilder out = new StringBuilder("(");
                buildMinMaxInt(schema.minimum, schema.maximum, out, 16, true);
                out.append(')');
                return addRule(ruleName, out.toString());
            }
            case NUMBER:
                return visitPrimitive(ruleName, "number");
            case BOOLEAN:
                return visitPrimitive(ruleName, "boolean");
            case NULL:
                return visitPrimitive(ruleName, "null");
            case ANY:
            default:
                return addRule(ruleName, addPrimitive("value", PRIMITIVE_RULES.get("value")));
        }
    }
}
