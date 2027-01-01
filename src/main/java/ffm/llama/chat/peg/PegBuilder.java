package ffm.llama.chat.peg;

import ffm.llama.chat.peg.Op.*;
import ffm.llama.grammar.JsonSchema;
import ffm.llama.grammar.JsonSchemaGrammar;

import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.function.Supplier;

/**
 * Builds a {@link PegArena}. A port of llama.cpp's {@code common_peg_parser_builder}: the same parsers, with the same
 * names, in camel case.
 */
public class PegBuilder {
    
    final PegArena arena = new PegArena();
    
    public PegBuilder() {}
    
    public PegBuilder(PegTokens tokens) {
        arena.tokens = tokens;
    }
    
    Parser wrap(int id) {
        return new Parser(id, this);
    }
    
    Parser add(Op parser) {
        return wrap(arena.add(parser));
    }
    
    public PegTokens tokens() {
        return arena.tokens;
    }
    
    public Parser eps() {
        return add(new Epsilon());
    }
    
    public Parser start() {
        return add(new Start());
    }
    
    public Parser end() {
        return add(new End());
    }
    
    public Parser literal(String literal) {
        return add(new Literal(literal.getBytes(StandardCharsets.UTF_8), literal));
    }
    
    /** The special token with this text, or the text itself if no special token has it */
    public Parser token(String piece) {
        int token = arena.tokens.id(piece);
        if (token < 0) return literal(piece);
        return add(new Token(token, piece));
    }
    
    /** One of the tokens, or with {@code negate} one token that is none of them. Negated tokens must all be special */
    public Parser token(List<String> pieces, boolean negate) {
        if (!negate) {
            List<Parser> alternatives = new ArrayList<>();
            for (String piece : pieces) alternatives.add(token(piece));
            return choice(alternatives);
        }
        int[] tokens = new int[pieces.size()];
        for (int i = 0; i < tokens.length; i++) {
            tokens[i] = arena.tokens.id(pieces.get(i));
            if (tokens[i] < 0) throw new IllegalArgumentException("token is not registered with the builder: " + pieces.get(i));
        }
        return add(new TokenNot(tokens));
    }
    
    public Parser sequence(Parser... parsers) {
        return sequence(Arrays.asList(parsers));
    }
    
    /** The parsers one after another. Nested sequences are flattened */
    public Parser sequence(List<Parser> parsers) {
        List<Integer> flattened = new ArrayList<>();
        for (Parser p : parsers) {
            if (arena.get(p.id) instanceof Sequence seq) {
                for (int child : seq.children) flattened.add(child);
            } else {
                flattened.add(p.id);
            }
        }
        return add(new Sequence(flattened.stream().mapToInt(Integer::intValue).toArray()));
    }
    
    public Parser choice(Parser... parsers) {
        return choice(Arrays.asList(parsers));
    }
    
    /** The first parser that matches. Nested choices are flattened */
    public Parser choice(List<Parser> parsers) {
        List<Integer> flattened = new ArrayList<>();
        for (Parser p : parsers) {
            if (arena.get(p.id) instanceof Choice choice) {
                for (int child : choice.children) flattened.add(child);
            } else {
                flattened.add(p.id);
            }
        }
        return add(new Choice(flattened.stream().mapToInt(Integer::intValue).toArray()));
    }
    
    public Parser oneOrMore(Parser p) {
        return repeat(p, 1, -1);
    }
    
    public Parser zeroOrMore(Parser p) {
        return repeat(p, 0, -1);
    }
    
    public Parser optional(Parser p) {
        return repeat(p, 0, 1);
    }
    
    /** Matches where the parser would, without taking any input */
    public Parser peek(Parser p) {
        return add(new And(p.id));
    }
    
    /** Matches, without taking any input, where the parser would not */
    public Parser negate(Parser p) {
        return add(new Not(p.id));
    }
    
    /** One code point */
    public Parser any() {
        return add(new Any());
    }
    
    public Parser chars(String classes) {
        return chars(classes, 1, -1);
    }
    
    /**
     * Code points from a character class such as {@code [a-z0-9]} or {@code [^"]}
     *
     * @param max -1 for unbounded
     */
    public Parser chars(String classes, int min, int max) {
        boolean[] negated = new boolean[1];
        int[] ranges = parseCharClasses(classes, negated);
        return add(new Chars(classes, ranges, negated[0], min, max));
    }
    
    public Parser ref(String name) {
        return add(new Ref(name));
    }
    
    /** Any whitespace, possibly none */
    public Parser space() {
        return add(new Space());
    }
    
    /** Text up to the delimiter, without it */
    public Parser until(String delimiter) {
        return untilOneOf(List.of(delimiter));
    }
    
    /** Text up to the first of the delimiters, without it */
    public Parser untilOneOf(List<String> delimiters) {
        Until p = new Until();
        for (String d : delimiters) p.branches.add(new Branch(literal(d).id, Op.INVALID));
        p.matcher = untilMatcher(p.branches, p.include);
        return add(p);
    }
    
    /** Text up to where the delimiter parser, made of literals, tokens and choices of them, matches */
    public Parser until(Parser delimiter) {
        Until p = new Until();
        p.branches.add(new Branch(delimiter.id, Op.INVALID));
        p.matcher = untilMatcher(p.branches, p.include);
        return add(p);
    }
    
    /** The rest of the input */
    public Parser rest() {
        return untilOneOf(List.of());
    }
    
    /** A branch of {@link #through}: a delimiter, then what follows it, or null for nothing */
    public record ThroughBranch(Parser delimiter, Parser rest) {}
    
    /**
     * Content up to the first delimiter of the branches, then that delimiter and its branch's rest. With
     * {@code optional} the input may end before any delimiter
     */
    public Parser through(Parser content, List<ThroughBranch> branches, boolean optional) {
        if (branches.isEmpty()) throw new IllegalArgumentException("through requires at least one branch");
        Until p = new Until();
        for (ThroughBranch b : branches) p.branches.add(new Branch(b.delimiter().id, b.rest() == null ? Op.INVALID : b.rest().id));
        p.include = true;
        p.optional = optional;
        p.content = content.id;
        p.matcher = untilMatcher(p.branches, p.include);
        return add(p);
    }
    
    public Parser through(Parser content, Parser delimiter) {
        return through(content, List.of(new ThroughBranch(delimiter, null)), false);
    }
    
    public Parser through(Parser content, String delimiter) {
        return through(content, literal(delimiter));
    }
    
    /** @param max -1 for unbounded */
    public Parser repeat(Parser p, int min, int max) {
        return add(new Repetition(p.id, min, max));
    }
    
    public Parser repeat(Parser p, int n) {
        return repeat(p, n, n);
    }
    
    public Parser doubleQuotedString() {
        return rule("double-quoted-string", () -> sequence(literal("\""), stringContent('"'), literal("\"")));
    }
    
    public Parser singleQuotedString() {
        return rule("single-quoted-string", () -> sequence(literal("'"), stringContent('\''), literal("'")));
    }
    
    public Parser quotedString() {
        return rule("quoted-string", () -> choice(doubleQuotedString(), singleQuotedString()));
    }
    
    /** The inside of a string with JSON escapes, up to the delimiter, which it does not take */
    public Parser stringContent(char delimiter) {
        return add(new StringContent((byte) delimiter));
    }
    
    public Parser jsonNumber() {
        return rule("json-number", () -> {
            Parser digit19 = chars("[1-9]", 1, 1);
            Parser digits = chars("[0-9]");
            Parser intPart = choice(literal("0"), sequence(digit19, chars("[0-9]", 0, -1)));
            Parser frac = sequence(literal("."), digits);
            Parser exp = sequence(choice(literal("e"), literal("E")), optional(chars("[+-]", 1, 1)), digits);
            // only commit the number when the next character cannot extend it
            Parser notContinued = negate(chars("[0-9.eE+-]", 1, 1));
            return sequence(optional(literal("-")), intPart, optional(frac), optional(exp), notContinued);
        });
    }
    
    public Parser jsonString() {
        return rule("json-string", () -> sequence(literal("\""), stringContent('"'), literal("\"")));
    }
    
    public Parser jsonBool() {
        return rule("json-bool", () -> choice(literal("true"), literal("false")));
    }
    
    public Parser jsonNull() {
        return rule("json-null", () -> literal("null"));
    }
    
    public Parser jsonObject() {
        return rule("json-object", () -> {
            Parser ws = space();
            Parser member = sequence(jsonString(), ws, literal(":"), ws, json());
            Parser members = sequence(member, zeroOrMore(sequence(ws, literal(","), ws, member)));
            return sequence(literal("{"), ws, choice(literal("}"), sequence(members, ws, literal("}"))));
        });
    }
    
    public Parser jsonArray() {
        return rule("json-array", () -> {
            Parser ws = space();
            Parser elements = sequence(json(), zeroOrMore(sequence(ws, literal(","), ws, json())));
            return sequence(literal("["), ws, choice(literal("]"), sequence(elements, ws, literal("]"))));
        });
    }
    
    public Parser json() {
        return rule("json-value", () -> choice(jsonObject(), jsonArray(), jsonString(), jsonNumber(), jsonBool(), jsonNull()));
    }
    
    public Parser pythonString() {
        return rule("python-string", () -> choice(doubleQuotedString(), singleQuotedString()));
    }
    
    public Parser pythonNumber() {
        return jsonNumber();
    }
    
    public Parser pythonBool() {
        return rule("python-bool", () -> choice(literal("True"), literal("False")));
    }
    
    public Parser pythonNull() {
        return rule("python-none", () -> literal("None"));
    }
    
    public Parser pythonDict() {
        return rule("python-dict", () -> {
            Parser ws = space();
            Parser member = sequence(pythonString(), ws, literal(":"), ws, pythonValue());
            Parser members = sequence(member, zeroOrMore(sequence(ws, literal(","), ws, member)));
            return sequence(literal("{"), ws, choice(literal("}"), sequence(members, ws, literal("}"))), ws);
        });
    }
    
    public Parser pythonArray() {
        return rule("python-array", () -> {
            Parser ws = space();
            Parser elements = sequence(pythonValue(), zeroOrMore(sequence(literal(","), ws, pythonValue())));
            return sequence(literal("["), ws, choice(literal("]"), sequence(elements, ws, literal("]"))), ws);
        });
    }
    
    public Parser pythonValue() {
        return rule("python-value", () -> choice(pythonDict(), pythonArray(), pythonString(), pythonNumber(), pythonBool(), pythonNull()));
    }
    
    /** A marker such as {@code <tag>} or {@code [TAG]} */
    public Parser marker() {
        Parser sharp = literal("<").plus(until(">")).plus(literal(">"));
        Parser square = literal("[").plus(until("]")).plus(literal("]"));
        return choice(sharp, square);
    }
    
    /** {@code "key": p} */
    public Parser jsonMember(String key, Parser p) {
        Parser ws = space();
        return sequence(literal("\"" + key + "\""), ws, literal(":"), ws, p);
    }
    
    /**
     * A parser whose grammar is the schema's, unless {@code raw} is set and the schema allows a string: then the
     * parser's own grammar is used, for a value written without quotes
     */
    public Parser schema(Parser p, String name, JsonSchema.Node node, boolean raw) {
        return add(new Schema(p.id, name, node, raw));
    }
    
    public Parser schema(Parser p, String name, JsonSchema.Node node) {
        return schema(p, name, node, false);
    }
    
    /** @param schema The schema as read by {@link ffm.llama.json.Json#parse} */
    public Parser schema(Parser p, String name, Object schema, boolean raw) {
        return schema(p, name, JsonSchema.of(schema).root, raw);
    }
    
    public Parser rule(String name, Parser p) {
        return rule(name, p, false);
    }
    
    /** A named rule. A trigger rule starts a lazy grammar */
    public Parser rule(String name, Parser p, boolean trigger) {
        String cleanName = JsonSchemaGrammar.formatRuleName(name);
        int ruleId = arena.add(new Rule(cleanName, p.id, trigger));
        arena.rules.put(cleanName, ruleId);
        return ref(cleanName);
    }
    
    public Parser rule(String name, Supplier<Parser> builder) {
        return rule(name, builder, false);
    }
    
    /** A named rule built once. The builder may refer to the rule by its name, to recurse */
    public Parser rule(String name, Supplier<Parser> builder, boolean trigger) {
        String cleanName = JsonSchemaGrammar.formatRuleName(name);
        if (arena.hasRule(cleanName)) return ref(cleanName);
        // a placeholder, so the builder can refer to the rule
        Parser placeholder = any();
        arena.rules.put(cleanName, arena.add(new Rule(cleanName, placeholder.id, trigger)));
        Parser parser = builder.get();
        arena.rules.put(cleanName, arena.add(new Rule(cleanName, parser.id, trigger)));
        return ref(cleanName);
    }
    
    public Parser triggerRule(String name, Parser p) {
        return rule(name, p, true);
    }
    
    public Parser triggerRule(String name, Supplier<Parser> builder) {
        return rule(name, builder, true);
    }
    
    /**
     * A trigger rule that a lazy grammar scans for: it starts with {@code start}, made of literals, tokens and choices
     * of them, and goes on with {@code rest}
     */
    public Parser triggerRule(String name, Parser start, Parser rest) {
        Trie scratch = new Trie();
        if (insertDelimiter(scratch, arena, start.id, Set.of(0)).contains(0)) {
            throw new IllegalArgumentException("trigger start must not match the empty string");
        }
        String cleanName = JsonSchemaGrammar.formatRuleName(name);
        Rule rule = new Rule(cleanName, start.plus(rest).id, true);
        rule.start = start.id;
        rule.rest = rest.id;
        arena.rules.put(cleanName, arena.add(rule));
        return ref(cleanName);
    }
    
    /** Nodes of the parser that the input ends inside of are left out of the tree */
    public Parser atomic(Parser p) {
        return add(new Atomic(p.id));
    }
    
    /** The parser, with a tree node that has the tag */
    public Parser tag(String tag, Parser p) {
        return add(new Tag(p.id, tag));
    }
    
    /** The parser, with this GBNF in the grammar instead of its own */
    public Parser gbnf(Parser p, String grammar) {
        return add(new Gbnf(p.id, grammar));
    }
    
    public void setRoot(Parser p) {
        arena.root = p.id;
    }
    
    public PegArena build() {
        arena.resolveRefs();
        return arena;
    }
    
    // ============================================================================
    // HELPERS
    // ============================================================================
    
    /**
     * Insert every delimiter the parser matches into the trie, from each node in {@code from}. A choice adds each
     * branch, a sequence joins every combination. Returns the end nodes
     */
    static Set<Integer> insertDelimiter(Trie trie, PegArena arena, int id, Set<Integer> from) {
        Op parser = arena.get(id);
        switch (parser) {
            case Tag p -> {
                return insertDelimiter(trie, arena, p.child, from);
            }
            case Atomic p -> {
                return insertDelimiter(trie, arena, p.child, from);
            }
            case Literal p -> {
                Set<Integer> ends = new TreeSet<>();
                byte[] bytes = p.literal();
                for (int node : from) {
                    int pos = 0;
                    while (pos < bytes.length) {
                        long r = Utf8.decode(bytes, pos);
                        if (Utf8.status(r) != Utf8.SUCCESS) break;
                        node = trie.extend(node, Trie.Symbol.codepoint(Utf8.codepoint(r)));
                        pos += Utf8.length(r);
                    }
                    ends.add(node);
                }
                return ends;
            }
            case Token p -> {
                Set<Integer> ends = new TreeSet<>();
                for (int node : from) ends.add(trie.extend(node, Trie.Symbol.token(p.token())));
                return ends;
            }
            case Choice p -> {
                Set<Integer> ends = new TreeSet<>();
                for (int child : p.children) ends.addAll(insertDelimiter(trie, arena, child, from));
                return ends;
            }
            case Sequence p -> {
                for (int child : p.children) from = insertDelimiter(trie, arena, child, from);
                return from;
            }
            default -> throw new IllegalArgumentException(
                    "a delimiter may only be a sequence of literals, tokens, and choices of them, possibly wrapped in tags and atomics");
        }
    }
    
    /** The matcher of an until parser, each delimiter valued by its branch */
    private Trie untilMatcher(List<Branch> branches, boolean include) {
        Trie matcher = new Trie();
        for (int b = 0; b < branches.size(); b++) {
            for (int end : insertDelimiter(matcher, arena, branches.get(b).delimiter, Set.of(0))) {
                if (end == 0) throw new IllegalArgumentException("delimiter must not match the empty string");
                // nothing follows a delimiter without include, so the first branch to claim it wins
                int owner = matcher.mark(end, b);
                if (owner != b && include) {
                    throw new IllegalArgumentException("until branches " + owner + " and " + b + " must not share a delimiter");
                }
            }
        }
        return matcher;
    }
    
    private static int hexValue(byte[] s, int pos, int count) {
        if (pos + count > s.length) return -1;
        int value = 0;
        for (int i = 0; i < count; i++) {
            int c = s[pos + i];
            int digit;
            if (c >= '0' && c <= '9') digit = c - '0';
            else if (c >= 'a' && c <= 'f') digit = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') digit = c - 'A' + 10;
            else return -1;
            value = (value << 4) + digit;
        }
        return value;
    }
    
    /** One character of a class: its code point and its length in bytes */
    private static long classChar(byte[] s, int pos) {
        if (s[pos] == '\\' && pos + 1 < s.length) {
            byte c = s[pos + 1];
            int hex = switch (c) {
                case 'x' -> 2;
                case 'u' -> 4;
                case 'U' -> 8;
                default -> 0;
            };
            if (hex > 0) {
                int value = hexValue(s, pos + 2, hex);
                // an invalid escape is the letter itself
                return value >= 0 ? pack(value, 2 + hex) : pack(c, 2);
            }
            return switch (c) {
                case 'n' -> pack('\n', 2);
                case 't' -> pack('\t', 2);
                case 'r' -> pack('\r', 2);
                default -> pack(c & 0xFF, 2);
            };
        }
        // each byte of a literal character, as llama.cpp reads it
        return pack(s[pos] & 0xFF, 1);
    }
    
    private static long pack(int codepoint, int length) {
        return ((long) length << 32) | (codepoint & 0xFFFFFFFFL);
    }
    
    /** The ranges of a character class, as start and end pairs */
    static int[] parseCharClasses(String classes, boolean[] negated) {
        byte[] content = classes.getBytes(StandardCharsets.UTF_8);
        int from = 0;
        int to = content.length;
        if (to > 0 && content[0] == '[') from = 1;
        if (to > from && content[to - 1] == ']') to--;
        if (from < to && content[from] == '^') {
            negated[0] = true;
            from++;
        }
        byte[] s = Arrays.copyOfRange(content, from, to);
        List<Integer> ranges = new ArrayList<>();
        int i = 0;
        while (i < s.length) {
            long start = classChar(s, i);
            i += (int) (start >>> 32);
            if (i + 1 < s.length && s[i] == '-') {
                long end = classChar(s, i + 1);
                ranges.add((int) start);
                ranges.add((int) end);
                i += 1 + (int) (end >>> 32);
            } else {
                ranges.add((int) start);
                ranges.add((int) start);
            }
        }
        return ranges.stream().mapToInt(Integer::intValue).toArray();
    }
}
