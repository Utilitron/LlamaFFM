package ffm.llama.chat.peg;

import ffm.llama.chat.peg.Op.*;
import ffm.llama.chat.peg.ParseResult.InvalidUtf8;
import ffm.llama.chat.peg.ParseResult.Type;
import ffm.llama.grammar.JsonSchemaGrammar;

import java.util.*;

/**
 * A set of parsers built by a {@link PegBuilder}, with a root to parse from. A port of llama.cpp's
 * {@code common_peg_arena}: it parses UTF-8 input that may end early, and turns the same parsers into a GBNF grammar.
 */
public final class PegArena {
    
    /** Only rules recurse, and a recursive rule is entered once per level of the input */
    static final int RULE_RECURSIVE_LIMIT = 64;
    
    final List<Op> parsers = new ArrayList<>();
    final Map<String, Integer> rules = new HashMap<>();
    int root = Op.INVALID;
    PegTokens tokens = PegTokens.NONE;
    /** The special tokens that the parsers match, by their text, once {@link #context} has looked for them */
    private volatile Map<String, Integer> matched;
    
    PegArena() {}
    
    int add(Op parser) {
        parsers.add(parser);
        return parsers.size() - 1;
    }
    
    Op get(int id) {
        return parsers.get(id);
    }
    
    int rule(String name) {
        Integer id = rules.get(name);
        if (id == null) throw new IllegalStateException("Rule not found: " + name);
        return id;
    }
    
    boolean hasRule(String name) {
        return rules.containsKey(name);
    }
    
    public int root() {
        return root;
    }
    
    public PegTokens tokens() {
        return tokens;
    }
    
    public boolean isEmpty() {
        return parsers.isEmpty();
    }
    
    /**
     * A context for a text that holds the special tokens as text. The parsers match a token by its id, so each place
     * with the text of a token that they look for is marked as that token.
     */
    public ParseContext context(String text, int flags) {
        Map<String, Integer> special = matchedTokens();
        if (special.isEmpty()) return new ParseContext(text, flags);
        List<String> pieces = new ArrayList<>();
        List<Integer> ids = new ArrayList<>();
        int plain = 0;
        for (int pos = 0; pos < text.length(); ) {
            String found = null;
            for (String token : special.keySet()) {
                if (text.startsWith(token, pos) && (found == null || token.length() > found.length())) found = token;
            }
            if (found == null) {
                pos++;
                continue;
            }
            if (plain < pos) {
                pieces.add(text.substring(plain, pos));
                ids.add(-1);
            }
            pieces.add(found);
            ids.add(special.get(found));
            pos += found.length();
            plain = pos;
        }
        if (plain < text.length()) {
            pieces.add(text.substring(plain));
            ids.add(-1);
        }
        return ParseContext.ofPieces(pieces.toArray(String[]::new), ids.stream().mapToInt(Integer::intValue).toArray(), flags);
    }
    
    private Map<String, Integer> matchedTokens() {
        Map<String, Integer> found = matched;
        if (found != null) return found;
        Set<Integer> used = new HashSet<>();
        for (Op parser : parsers) {
            if (parser instanceof Token t) used.add(t.token());
            else if (parser instanceof TokenNot t) for (int id : t.tokens()) used.add(id);
        }
        found = new HashMap<>();
        for (Map.Entry<String, Integer> e : tokens.ids().entrySet()) {
            if (!e.getKey().isEmpty() && used.contains(e.getValue())) found.put(e.getKey(), e.getValue());
        }
        matched = found;
        return found;
    }
    
    /** Parse from the root, at the start of the input */
    public ParseResult parse(ParseContext ctx) {
        return parse(ctx, 0);
    }
    
    public ParseResult parse(ParseContext ctx, int start) {
        if (root == Op.INVALID) throw new IllegalStateException("No root parser set");
        ctx.ruleDepth = new int[parsers.size()];
        return parse(root, ctx, start);
    }
    
    ParseResult parse(int id, ParseContext ctx, int start) {
        Op parser = parsers.get(id);
        return switch (parser) {
            case Epsilon e -> ParseResult.of(Type.SUCCESS, start);
            case Start s -> ParseResult.of(start == 0 ? Type.SUCCESS : Type.FAIL, start);
            case End e -> ParseResult.of(start >= ctx.input.length ? Type.SUCCESS : Type.FAIL, start);
            case Literal p -> literal(p, ctx, start);
            case Token p -> token(p.token(), false, null, ctx, start);
            case TokenNot p -> token(0, true, p.tokens(), ctx, start);
            case Sequence p -> sequence(p, ctx, start);
            case Choice p -> {
                for (int child : p.children) {
                    ParseResult result = parse(child, ctx, start);
                    if (!result.fail()) yield result;
                }
                yield ParseResult.of(Type.FAIL, start);
            }
            case Repetition p -> repetition(p, ctx, start);
            case And p -> ParseResult.of(parse(p.child, ctx, start).type(), start);
            case Not p -> {
                ParseResult result = parse(p.child, ctx, start);
                if (result.success()) yield ParseResult.of(Type.FAIL, start);
                if (result.needMoreInput()) yield ParseResult.of(Type.NEED_MORE_INPUT, start);
                yield ParseResult.of(Type.SUCCESS, start);
            }
            case Any a -> {
                long r = Utf8.decode(ctx.input, start);
                if (Utf8.status(r) == Utf8.INCOMPLETE) yield ParseResult.of(ctx.lenient() ? Type.NEED_MORE_INPUT : Type.FAIL, start);
                if (Utf8.status(r) == Utf8.INVALID) yield ParseResult.of(Type.FAIL, start);
                yield ParseResult.of(Type.SUCCESS, start, start + Utf8.length(r));
            }
            case Space s -> {
                int pos = start;
                while (pos < ctx.input.length && isSpace(ctx.input[pos])) pos++;
                yield ParseResult.of(Type.SUCCESS, start, pos);
            }
            case Chars p -> chars(p, ctx, start);
            case StringContent p -> string(p.delimiter(), ctx, start);
            case Until p -> p.include ? through(p, ctx, start) : until(p, ctx, start);
            case Schema p -> parse(p.child, ctx, start);
            case Rule p -> rule(p, ctx, start);
            case Tag p -> tag(p, ctx, start);
            case Ref p -> parse(rule(p.name()), ctx, start);
            case Atomic p -> {
                ParseResult result = parse(p.child, ctx, start);
                if (result.needMoreInput()) {
                    // the nodes of an incomplete atomic parser do not reach the tree
                    result = new ParseResult(result.type(), result.start(), result.end(), List.of(), result.invalidUtf8());
                }
                yield result;
            }
            case Gbnf p -> parse(p.child, ctx, start);
        };
    }
    
    /** Like C's isspace in the C locale */
    static boolean isSpace(byte b) {
        return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0B || b == 0x0C;
    }
    
    private static ParseResult literal(Literal p, ParseContext ctx, int start) {
        byte[] literal = p.literal();
        int pos = start;
        for (byte b : literal) {
            if (pos >= ctx.input.length) {
                if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start);
                return ParseResult.of(Type.NEED_MORE_INPUT, start, pos);
            }
            if (ctx.input[pos] != b) return ParseResult.of(Type.FAIL, start);
            pos++;
        }
        return ParseResult.of(Type.SUCCESS, start, pos);
    }
    
    private static ParseResult token(int token, boolean negate, int[] excluded, ParseContext ctx, int start) {
        if (start >= ctx.input.length) return ParseResult.of(ctx.lenient() ? Type.NEED_MORE_INPUT : Type.FAIL, start);
        if (start >= ctx.tokens.length) return ParseResult.of(Type.FAIL, start);
        int id = ctx.tokens[start];
        if (negate) {
            if (id < 0) return ParseResult.of(Type.FAIL, start);
            for (int t : excluded) if (t == id) return ParseResult.of(Type.FAIL, start);
        } else if (id != token) {
            return ParseResult.of(Type.FAIL, start);
        }
        // the rest of the piece, up to the next token or the end of the input
        int pos = start + 1;
        while (pos < ctx.input.length && ctx.tokens[pos] < 0) pos++;
        return ParseResult.of(Type.SUCCESS, start, pos);
    }
    
    private ParseResult sequence(Sequence p, ParseContext ctx, int start) {
        int pos = start;
        List<Integer> nodes = new ArrayList<>();
        List<InvalidUtf8> invalid = new ArrayList<>();
        for (int child : p.children) {
            ParseResult result = parse(child, ctx, pos);
            if (result.fail()) return ParseResult.of(Type.FAIL, start, result.end());
            nodes.addAll(result.nodes());
            invalid.addAll(result.invalidUtf8());
            if (result.needMoreInput()) return new ParseResult(Type.NEED_MORE_INPUT, start, result.end(), nodes, invalid);
            pos = result.end();
        }
        return new ParseResult(Type.SUCCESS, start, pos, nodes, invalid);
    }
    
    private ParseResult repetition(Repetition p, ParseContext ctx, int start) {
        int pos = start;
        int count = 0;
        List<Integer> nodes = new ArrayList<>();
        List<InvalidUtf8> invalid = new ArrayList<>();
        while (p.max == -1 || count < p.max) {
            if (pos >= ctx.input.length) break;
            ParseResult result = parse(p.child, ctx, pos);
            if (result.success()) {
                // an empty match would repeat forever
                if (result.end() == pos) break;
                nodes.addAll(result.nodes());
                invalid.addAll(result.invalidUtf8());
                pos = result.end();
                count++;
                continue;
            }
            if (result.needMoreInput()) {
                nodes.addAll(result.nodes());
                invalid.addAll(result.invalidUtf8());
                return new ParseResult(Type.NEED_MORE_INPUT, start, result.end(), nodes, invalid);
            }
            break;
        }
        if (p.min > 0 && count < p.min) {
            if (pos >= ctx.input.length && ctx.lenient()) return new ParseResult(Type.NEED_MORE_INPUT, start, pos, nodes, invalid);
            return ParseResult.of(Type.FAIL, start, pos);
        }
        return new ParseResult(Type.SUCCESS, start, pos, nodes, invalid);
    }
    
    private static ParseResult chars(Chars p, ParseContext ctx, int start) {
        int pos = start;
        int count = 0;
        while (p.max() == -1 || count < p.max()) {
            long r = Utf8.decode(ctx.input, pos);
            int status = Utf8.status(r);
            if (status == Utf8.INCOMPLETE) {
                if (count >= p.min()) return ParseResult.of(Type.SUCCESS, start, pos);
                if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start);
                return ParseResult.of(Type.NEED_MORE_INPUT, start, pos);
            }
            if (status == Utf8.INVALID) {
                if (count >= p.min()) return ParseResult.of(Type.SUCCESS, start, pos);
                return ParseResult.of(Type.FAIL, start);
            }
            if (!p.matches(Utf8.codepoint(r))) break;
            pos += Utf8.length(r);
            count++;
        }
        if (count < p.min()) {
            if (pos >= ctx.input.length && ctx.lenient()) return ParseResult.of(Type.NEED_MORE_INPUT, start, pos);
            return ParseResult.of(Type.FAIL, start, pos);
        }
        return ParseResult.of(Type.SUCCESS, start, pos);
    }
    
    private static boolean isHex(byte c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    
    /** The content of a quoted string, up to its closing delimiter, which it does not take */
    private static ParseResult string(byte delimiter, ParseContext ctx, int start) {
        byte[] in = ctx.input;
        int pos = start;
        while (pos < in.length) {
            byte c = in[pos];
            if (c == delimiter) return ParseResult.of(Type.SUCCESS, start, pos);
            if (c == '\\') {
                int save = pos;
                pos++;
                if (pos >= in.length) {
                    if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start);
                    // a lone backslash at the end is left out
                    return ParseResult.of(Type.NEED_MORE_INPUT, start, save);
                }
                byte e = in[pos];
                if (e == delimiter || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                    pos++;
                } else if (e == 'u') {
                    pos++;
                    for (int i = 0; i < 4; i++) {
                        if (pos >= in.length) {
                            if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start);
                            // an incomplete escape is left out
                            return ParseResult.of(Type.NEED_MORE_INPUT, start, save);
                        }
                        if (!isHex(in[pos])) return ParseResult.of(Type.FAIL, start);
                        pos++;
                    }
                } else {
                    return ParseResult.of(Type.FAIL, start);
                }
            } else {
                long r = Utf8.decode(in, pos);
                if (Utf8.status(r) == Utf8.INCOMPLETE) {
                    if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start);
                    return ParseResult.of(Type.NEED_MORE_INPUT, start, pos);
                }
                if (Utf8.status(r) == Utf8.INVALID) return ParseResult.of(Type.FAIL, start);
                pos += Utf8.length(r);
            }
        }
        if (!ctx.lenient()) return ParseResult.of(Type.FAIL, start, pos);
        return ParseResult.of(Type.NEED_MORE_INPUT, start, pos);
    }
    
    private static ParseResult until(Until p, ParseContext ctx, int start) {
        Trie matcher = p.matcher;
        int pos = start;
        int lastValid = start;
        List<InvalidUtf8> invalid = new ArrayList<>();
        while (pos < ctx.input.length) {
            Trie.Step step = matcher.next(ctx.input, ctx.tokens, pos);
            if (step.status() == Utf8.INCOMPLETE && ctx.lenient()) {
                // the rest of the sequence may still arrive
                return new ParseResult(Type.NEED_MORE_INPUT, start, lastValid, List.of(), invalid);
            }
            if (step.status() != Utf8.SUCCESS) {
                // a delimiter cannot start inside bytes that fail to decode
                invalid.add(new InvalidUtf8(pos, step.length()));
                pos += step.length();
                lastValid = pos;
                continue;
            }
            Trie.Match match = matcher.checkAt(ctx.input, ctx.tokens, pos);
            if (match == Trie.Match.COMPLETE_MATCH) return new ParseResult(Type.SUCCESS, start, pos, List.of(), invalid);
            if (match == Trie.Match.PARTIAL_MATCH && !ctx.complete()) {
                // a delimiter may be forming at the end. On a complete input the bytes are text
                return new ParseResult(Type.SUCCESS, start, pos, List.of(), invalid);
            }
            pos += step.length();
            lastValid = pos;
        }
        if (lastValid == ctx.input.length && ctx.lenient()) {
            return new ParseResult(Type.NEED_MORE_INPUT, start, lastValid, List.of(), invalid);
        }
        return new ParseResult(Type.SUCCESS, start, lastValid, List.of(), invalid);
    }
    
    /** Content, then the first branch whose delimiter and rest follow it */
    private ParseResult through(Until p, ParseContext ctx, int start) {
        ParseResult content = parse(p.content, ctx, start);
        if (content.fail() || content.needMoreInput()) return content;
        int pos = content.end();
        for (Branch branch : p.branches) {
            List<Integer> nodes = new ArrayList<>(content.nodes());
            List<InvalidUtf8> invalid = new ArrayList<>(content.invalidUtf8());
            int end = pos;
            boolean matched = true;
            for (int id : new int[] {branch.delimiter, branch.rest}) {
                if (id == Op.INVALID) continue;
                ParseResult result = parse(id, ctx, end);
                if (result.fail()) {
                    matched = false;
                    break;
                }
                nodes.addAll(result.nodes());
                invalid.addAll(result.invalidUtf8());
                end = result.end();
                if (result.needMoreInput()) return new ParseResult(Type.NEED_MORE_INPUT, start, end, nodes, invalid);
            }
            if (matched) return new ParseResult(Type.SUCCESS, start, end, nodes, invalid);
        }
        if (p.optional && pos == ctx.input.length) {
            return new ParseResult(ctx.lenient() ? Type.NEED_MORE_INPUT : Type.SUCCESS, start, pos, content.nodes(), content.invalidUtf8());
        }
        return ParseResult.of(Type.FAIL, start, pos);
    }
    
    private ParseResult rule(Rule p, ParseContext ctx, int start) {
        if (ctx.ruleDepth[p.child] >= RULE_RECURSIVE_LIMIT) {
            throw new PegRecursionException("input is nested more than " + RULE_RECURSIVE_LIMIT + " levels deep");
        }
        ctx.ruleDepth[p.child]++;
        ParseResult result;
        try {
            result = parse(p.child, ctx, start);
        } finally {
            ctx.ruleDepth[p.child]--;
        }
        if (result.fail()) return result;
        return node(p.name, "", result, ctx);
    }
    
    private ParseResult tag(Tag p, ParseContext ctx, int start) {
        ParseResult result = parse(p.child, ctx, start);
        if (result.fail()) return result;
        return node("", p.tag, result, ctx);
    }
    
    private static ParseResult node(String rule, String tag, ParseResult result, ParseContext ctx) {
        String text = result.start() < ctx.input.length ? Utf8.text(ctx.input, result.start(), result.end()) : "";
        int id = ctx.ast.add(rule, tag, result.start(), result.end(), text, result.nodes(), result.needMoreInput(), result.invalidUtf8());
        return new ParseResult(result.type(), result.start(), result.end(), List.of(id), result.invalidUtf8());
    }
    
    // ============================================================================
    // BUILDING
    // ============================================================================
    
    private int resolveRef(int id) {
        return parsers.get(id) instanceof Ref ref ? rule(ref.name()) : id;
    }
    
    /** Replace references to rules by the rules themselves */
    void resolveRefs() {
        for (Op parser : parsers) {
            switch (parser) {
                case Sequence p -> {
                    for (int i = 0; i < p.children.length; i++) p.children[i] = resolveRef(p.children[i]);
                }
                case Choice p -> {
                    for (int i = 0; i < p.children.length; i++) p.children[i] = resolveRef(p.children[i]);
                }
                case Repetition p -> p.child = resolveRef(p.child);
                case And p -> p.child = resolveRef(p.child);
                case Not p -> p.child = resolveRef(p.child);
                case Tag p -> p.child = resolveRef(p.child);
                case Atomic p -> p.child = resolveRef(p.child);
                case Gbnf p -> p.child = resolveRef(p.child);
                case Schema p -> p.child = resolveRef(p.child);
                case Until p -> {
                    if (p.content != Op.INVALID) p.content = resolveRef(p.content);
                    for (Branch branch : p.branches) {
                        branch.delimiter = resolveRef(branch.delimiter);
                        if (branch.rest != Op.INVALID) branch.rest = resolveRef(branch.rest);
                    }
                }
                case Rule p -> {
                    p.child = resolveRef(p.child);
                    if (p.start != Op.INVALID) {
                        p.start = resolveRef(p.start);
                        p.rest = resolveRef(p.rest);
                    }
                }
                default -> {
                }
            }
        }
        if (root != Op.INVALID) root = resolveRef(root);
    }
    
    /** Add the grammar of the parsers to the builder. See {@link PegGrammar} */
    public void buildGrammar(JsonSchemaGrammar.Builder builder, boolean lazy) {
        new PegGrammar(this, builder).build(lazy);
    }
    
    /** The parser as text, for debugging */
    public String dump(int id) {
        return dump(id, new HashSet<>());
    }
    
    private String dump(int id, Set<Integer> visited) {
        if (!visited.add(id)) return "[cycle]";
        Op parser = parsers.get(id);
        return switch (parser) {
            case Epsilon e -> "Epsilon";
            case Start s -> "Start";
            case End e -> "End";
            case Literal p -> "Literal(" + p.text() + ")";
            case Token p -> "Token(" + p.piece() + ", " + p.token() + ")";
            case TokenNot p -> "TokenNot(" + join(Arrays.stream(p.tokens()).mapToObj(String::valueOf).toList()) + ")";
            case Sequence p -> "Sequence(" + join(Arrays.stream(p.children).mapToObj(c -> dump(c, visited)).toList()) + ")";
            case Choice p -> "Choice(" + join(Arrays.stream(p.children).mapToObj(c -> dump(c, visited)).toList()) + ")";
            case Repetition p -> "Repetition(" + dump(p.child, visited) + ", " + p.min + ", " + (p.max == -1 ? "unbounded" : String.valueOf(p.max)) + ")";
            case And p -> "And(" + dump(p.child, visited) + ")";
            case Not p -> "Not(" + dump(p.child, visited) + ")";
            case Atomic p -> "Atomic(" + dump(p.child, visited) + ")";
            case Gbnf p -> "Gbnf(" + p.grammar + ", " + dump(p.child, visited) + ")";
            case Any a -> "Any";
            case Space s -> "Space";
            case Chars p -> "CharRepeat(" + p.pattern() + ", " + p.min() + ", " + (p.max() == -1 ? "unbounded" : String.valueOf(p.max())) + ")";
            case StringContent p -> "String(" + (char) p.delimiter() + ")";
            case Until p -> {
                List<String> branches = new ArrayList<>();
                for (Branch branch : p.branches) {
                    String text = dump(branch.delimiter, visited);
                    if (branch.rest != Op.INVALID) text += " " + dump(branch.rest, visited);
                    branches.add(text);
                }
                if (p.include) yield "Until(" + dump(p.content, visited) + ", " + String.join(" | ", branches) + (p.optional ? ", optional" : "") + ")";
                yield "Until(" + String.join(" | ", branches) + ")";
            }
            case Schema p -> "Schema(" + dump(p.child, visited) + ", " + (p.node != null ? kindName(p.node.kind) : "null") + ")";
            case Rule p -> "Rule(" + p.name + ", " + dump(p.child, visited) + ")";
            case Ref p -> "Ref(" + p.name() + ")";
            case Tag p -> "Tag(" + p.tag + ", " + dump(p.child, visited) + ")";
        };
    }
    
    private static String kindName(ffm.llama.grammar.JsonSchema.Kind kind) {
        return switch (kind) {
            case ANY_OF -> "anyOf";
            case ALL_OF -> "allOf";
            default -> kind.name().toLowerCase(Locale.ROOT);
        };
    }
    
    private static String join(List<String> parts) {
        return String.join(", ", parts);
    }
}
