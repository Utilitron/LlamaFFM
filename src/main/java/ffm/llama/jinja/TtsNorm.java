package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * llama.cpp's text normalization for speech templates ({@code common/chat-tts-norm.cpp}, specified in its
 * {@code docs/tts-norm-patterns.md}): a small matching language that gives the same result everywhere, and the
 * functions {@code tts_norm_scan}, {@code tts_norm_sub}, {@code tts_dict} and {@code tts_g2p} that a model's
 * {@code tts} template calls. Chat templates do not get them.
 * <p>It is not a regular expression engine: alternatives are tried in order and the first that matches is kept, and
 * quantifiers never give back what they took, so nothing is tried twice.
 */
public final class TtsNorm {
    
    private TtsNorm() {}
    
    /**
     * A model's dictionary, such as a pronunciation lexicon
     *
     * @param keys   sorted by their UTF-8 bytes
     * @param values the JSON document of each key
     */
    public record Dictionary(List<String> keys, List<String> values) {
        public Dictionary {
            keys = List.copyOf(keys);
            values = List.copyOf(values);
        }
        
        /** The JSON document of the key, or null */
        public String find(String key) {
            int lo = 0, hi = keys.size();
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (BY_CODEPOINT.compare(keys.get(mid), key) < 0) lo = mid + 1;
                else hi = mid;
            }
            if (lo == keys.size() || !keys.get(lo).equals(key)) return null;
            if (lo >= values.size()) throw new TemplateException("tts_dict: malformed dictionary, a key has no value");
            return values.get(lo);
        }
    }
    
    /** UTF-8 byte order is codepoint order */
    private static final Comparator<String> BY_CODEPOINT = (a, b) -> {
        int i = 0, j = 0;
        while (i < a.length() && j < b.length()) {
            int x = a.codePointAt(i), y = b.codePointAt(j);
            if (x != y) return Integer.compare(x, y);
            i += Character.charCount(x);
            j += Character.charCount(y);
        }
        return Boolean.compare(i < a.length(), j < b.length());
    };
    
    /**
     * What a template's {@code tts_dict} and {@code tts_g2p} read
     *
     * @param dictionaries the model's dictionaries by name
     * @param g2p          the pronunciation of a word, as phonemes separated by spaces, or empty if there is none; or null
     */
    public record Functions(Map<String, Dictionary> dictionaries, Function<String, String> g2p) {
        public static final Functions NONE = new Functions(Map.of(), null);
        
        public Functions {
            dictionaries = Map.copyOf(dictionaries);
        }
    }
    
    // ------------------------------------------------------------------ classes
    
    private static final int[][] SPACE = {
            {0x0009, 0x000D}, {0x0020, 0x0020}, {0x0085, 0x0085}, {0x00A0, 0x00A0}, {0x1680, 0x1680},
            {0x2000, 0x200A}, {0x2028, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}};
    
    private static final int[][] PUNCT = {
            {0x0021, 0x002F}, {0x003A, 0x0040}, {0x005B, 0x0060}, {0x007B, 0x007E},
            {0x00A1, 0x00A9}, {0x00AB, 0x00B4}, {0x00B6, 0x00B9}, {0x00BB, 0x00BF}, {0x00D7, 0x00D7}, {0x00F7, 0x00F7},
            {0x2010, 0x2027}, {0x2030, 0x205E}, {0x20A0, 0x20CF}, {0x2100, 0x218F}, {0x2190, 0x2BFF},
            {0x3001, 0x3003}, {0x3008, 0x3020}, {0x3030, 0x3030}, {0x303D, 0x303D}, {0x30FB, 0x30FB},
            {0xFE10, 0xFE19}, {0xFE30, 0xFE4F}, {0xFE50, 0xFE6B},
            {0xFF01, 0xFF0F}, {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40}, {0xFF5B, 0xFF65},
            {0x1F000, 0x1FAFF}};
    
    private static final int[][] CONTROL = {
            {0x0000, 0x001F}, {0x007F, 0x009F}, {0x200B, 0x200F}, {0x2060, 0x206F}, {0xFEFF, 0xFEFF}};
    
    private static final int[][] HAN = {
            {0x2E80, 0x2FDF}, {0x3005, 0x3005}, {0x3007, 0x3007}, {0x3021, 0x3029}, {0x3038, 0x303B},
            {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x323AF}};
    
    private static boolean in(int[][] ranges, int c) {
        for (int[] r : ranges) if (c >= r[0] && c <= r[1]) return true;
        return false;
    }
    
    private static boolean isAlpha(int c) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
        if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
        return c >= 0xC0 && !in(SPACE, c) && !in(PUNCT, c) && !in(CONTROL, c);
    }
    
    private static boolean classMatch(char kind, int c) {
        return switch (kind) {
            case 'd' -> c >= '0' && c <= '9';
            case 's' -> in(SPACE, c);
            case 'p' -> in(PUNCT, c);
            case 'a' -> isAlpha(c);
            case 'w' -> isAlpha(c) || (c >= '0' && c <= '9');
            case 'u' -> c >= 'A' && c <= 'Z';
            case 'l' -> c >= 'a' && c <= 'z';
            case 'h' -> in(HAN, c);
            case 'c' -> in(CONTROL, c);
            default -> false;
        };
    }
    
    private static boolean isClassLetter(int c) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        return c < 0x80 && "dspawulhc".indexOf(c) >= 0;
    }
    
    private static int lower(int c) {
        return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
    }
    
    private static int swapCase(int c) {
        if (c >= 'A' && c <= 'Z') return c + ('a' - 'A');
        if (c >= 'a' && c <= 'z') return c - ('a' - 'A');
        return c;
    }
    
    private static boolean isAsciiAlnum(int c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    
    // ------------------------------------------------------------------ tree
    
    private enum Op { LITERAL, SET, ANY, START, END, BOUNDARY, GROUP, LOOKAHEAD, LOOKBEHIND }
    
    private record CharClass(char kind, boolean neg) {}
    
    private static final class CharSet {
        boolean neg;
        final List<int[]> ranges = new ArrayList<>();
        final List<CharClass> classes = new ArrayList<>();
    }
    
    private static final class Node {
        Op op = Op.GROUP;
        int cp;
        CharSet set = new CharSet();
        List<List<Item>> alts = new ArrayList<>();
        int capture = -1;
        boolean neg;
    }
    
    private static final class Item {
        Node atom;
        int min = 1;
        int max = 1;
    }
    
    private static final int INF = Integer.MAX_VALUE;
    private static final int MAX_REPEAT = 1000;
    private static final int MAX_PATTERN_BYTES = 4096;
    
    private static boolean zeroWidth(Op op) {
        return op == Op.START || op == Op.END || op == Op.BOUNDARY || op == Op.LOOKAHEAD || op == Op.LOOKBEHIND;
    }
    
    // ------------------------------------------------------------------ parser
    
    private static final class Parser {
        final int[] s;
        int p;
        int captures;
        
        Parser(int[] s) {
            this.s = s;
        }
        
        TemplateException fail(String message) {
            return new TemplateException("invalid TTS norm pattern: " + message + " at position " + p);
        }
        
        boolean eof() { return p >= s.length; }
        int peek() { return s[p]; }
        boolean peekIs(int c) { return !eof() && s[p] == c; }
        
        void expect(int c, String what) {
            if (!peekIs(c)) throw fail("expected " + what);
            p++;
        }
        
        List<List<Item>> alts() {
            List<List<Item>> alts = new ArrayList<>();
            alts.add(seq());
            while (peekIs('|')) {
                p++;
                alts.add(seq());
            }
            return alts;
        }
        
        List<Item> seq() {
            List<Item> seq = new ArrayList<>();
            while (!eof() && peek() != '|' && peek() != ')') {
                Item item = new Item();
                item.atom = atom();
                quantifier(item);
                seq.add(item);
            }
            return seq;
        }
        
        int number() {
            if (eof() || peek() < '0' || peek() > '9') throw fail("expected number in quantifier");
            int v = 0;
            while (!eof() && peek() >= '0' && peek() <= '9') {
                v = v * 10 + (peek() - '0');
                if (v > MAX_REPEAT) throw fail("repetition count exceeds " + MAX_REPEAT);
                p++;
            }
            return v;
        }
        
        void quantifier(Item item) {
            if (eof()) return;
            int c = peek();
            if (c != '?' && c != '*' && c != '+' && c != '{') return;
            if (zeroWidth(item.atom.op)) throw fail("zero-width assertion cannot be repeated");
            p++;
            if (c == '?') {
                item.min = 0;
                item.max = 1;
            } else if (c == '*') {
                item.min = 0;
                item.max = INF;
            } else if (c == '+') {
                item.min = 1;
                item.max = INF;
            } else {
                item.min = number();
                item.max = item.min;
                if (peekIs(',')) {
                    p++;
                    item.max = peekIs('}') ? INF : number();
                }
                expect('}', "'}' to close quantifier");
                if (item.max < item.min) throw fail("quantifier max is smaller than min");
            }
            if (!eof() && (peek() == '?' || peek() == '*' || peek() == '+' || peek() == '{')) throw fail("multiple quantifiers");
        }
        
        Node group() {
            Node node = new Node();
            node.op = Op.GROUP;
            if (peekIs('?')) {
                p++;
                if (eof()) throw fail("unterminated group");
                int c = peek();
                if (c == ':') {
                    p++;
                } else if (c == '=' || c == '!') {
                    p++;
                    node.op = Op.LOOKAHEAD;
                    node.neg = c == '!';
                } else if (c == '<' && p + 1 < s.length && (s[p + 1] == '=' || s[p + 1] == '!')) {
                    node.op = Op.LOOKBEHIND;
                    node.neg = s[p + 1] == '!';
                    p += 2;
                    if (eof() || peek() == ')') throw fail("lookbehind must contain exactly one codepoint matcher");
                    Item item = new Item();
                    item.atom = atom();
                    if (item.atom.op != Op.LITERAL && item.atom.op != Op.SET && item.atom.op != Op.ANY) {
                        throw fail("lookbehind must contain exactly one codepoint matcher");
                    }
                    if (!peekIs(')')) throw fail("lookbehind must contain exactly one codepoint matcher");
                    p++;
                    node.alts.add(new ArrayList<>(List.of(item)));
                    return node;
                } else if (c == 'i') {
                    throw fail("(?i) is only allowed at the start of the pattern");
                } else {
                    throw fail("unknown group type");
                }
            } else {
                node.capture = captures++;
            }
            node.alts = alts();
            expect(')', "')' to close group");
            return node;
        }
        
        /** After a '%': a class (returned), or a literal or the boundary (in out: [0] literal, [1] 1 for the boundary) */
        CharClass escape(boolean inSet, int[] out) {
            out[1] = 0;
            if (eof()) throw fail("dangling '%'");
            int e = s[p++];
            if (isClassLetter(e)) return new CharClass((char) lower(e), e >= 'A' && e <= 'Z');
            if (e == 'b' && !inSet) {
                out[1] = 1;
                return null;
            }
            if (isAsciiAlnum(e)) {
                p--;
                throw fail("unknown escape '%" + (char) e + "'");
            }
            out[0] = e;
            return null;
        }
        
        Node set() {
            Node node = new Node();
            node.op = Op.SET;
            if (peekIs('^')) {
                node.set.neg = true;
                p++;
            }
            boolean empty = true;
            int[] out = new int[2];
            while (true) {
                if (eof()) throw fail("unterminated set");
                if (peek() == ']') {
                    p++;
                    break;
                }
                empty = false;
                int lo;
                if (peek() == '%') {
                    p++;
                    CharClass cls = escape(true, out);
                    if (cls != null) {
                        node.set.classes.add(cls);
                        continue;
                    }
                    lo = out[0];
                } else {
                    lo = s[p++];
                }
                int hi = lo;
                if (peekIs('-') && p + 1 < s.length && s[p + 1] != ']') {
                    p++;
                    if (peek() == '%') {
                        p++;
                        if (escape(true, out) != null) throw fail("character class cannot be used in a range");
                        hi = out[0];
                    } else {
                        hi = s[p++];
                    }
                    if (hi < lo) throw fail("invalid range in set");
                }
                node.set.ranges.add(new int[]{lo, hi});
            }
            if (empty) throw fail("empty set");
            return node;
        }
        
        Node atom() {
            int c = s[p++];
            Node node = new Node();
            switch (c) {
                case '(' -> {
                    return group();
                }
                case '[' -> {
                    return set();
                }
                case '.' -> node.op = Op.ANY;
                case '^' -> node.op = Op.START;
                case '$' -> node.op = Op.END;
                case '%' -> {
                    int[] out = new int[2];
                    CharClass cls = escape(false, out);
                    if (cls != null) {
                        node.op = Op.SET;
                        node.set.classes.add(cls);
                    } else if (out[1] == 1) {
                        node.op = Op.BOUNDARY;
                    } else {
                        node.op = Op.LITERAL;
                        node.cp = out[0];
                    }
                }
                case '?', '*', '+', '{' -> {
                    p--;
                    throw fail("nothing to repeat");
                }
                case ']', '}' -> {
                    p--;
                    throw fail("unescaped '" + (char) c + "', use '%" + (char) c + "'");
                }
                default -> {
                    node.op = Op.LITERAL;
                    node.cp = c;
                }
            }
            return node;
        }
    }
    
    // ------------------------------------------------------------------ pattern
    
    /** A pattern. Invalid ones throw a {@link TemplateException} that tells where */
    public static final class Pattern {
        private final Node root;
        private final int captures;
        private final boolean icase;
        
        public Pattern(String source) {
            if (source.getBytes(java.nio.charset.StandardCharsets.UTF_8).length > MAX_PATTERN_BYTES) {
                throw new TemplateException("invalid TTS norm pattern: pattern is longer than " + MAX_PATTERN_BYTES + " bytes");
            }
            Parser parser = new Parser(source.codePoints().toArray());
            boolean ignoreCase = false;
            if (parser.s.length >= 4 && parser.s[0] == '(' && parser.s[1] == '?' && parser.s[2] == 'i' && parser.s[3] == ')') {
                ignoreCase = true;
                parser.p = 4;
            }
            Node node = new Node();
            node.op = Op.GROUP;
            node.alts = parser.alts();
            if (!parser.eof()) throw parser.fail("unbalanced ')'");
            root = node;
            captures = parser.captures;
            icase = ignoreCase;
        }
        
        public int groupCount() {
            return captures;
        }
        
        /** The end of a match at pos, or -1; groups gets the [start, end) of each capture, or -1, -1 */
        int matchAt(int[] text, int pos, int[][] groups) {
            Matcher m = new Matcher(text, icase, captures);
            int[] end = {pos};
            if (!m.alts(root.alts, pos, end)) return -1;
            for (int i = 0; i < captures; i++) groups[i] = m.caps[i].clone();
            return end[0];
        }
    }
    
    private static final class Matcher {
        final int[] t;
        final boolean icase;
        int[][] caps;
        
        Matcher(int[] t, boolean icase, int captures) {
            this.t = t;
            this.icase = icase;
            caps = new int[captures][];
            for (int i = 0; i < captures; i++) caps[i] = new int[]{-1, -1};
        }
        
        int[][] save() {
            int[][] copy = new int[caps.length][];
            for (int i = 0; i < caps.length; i++) copy[i] = caps[i].clone();
            return copy;
        }
        
        boolean isW(int i) {
            return i < t.length && classMatch('w', t[i]);
        }
        
        boolean setMatch(CharSet set, int c) {
            boolean m = setTest(set, c);
            if (!m && icase) {
                int o = swapCase(c);
                if (o != c) m = setTest(set, o);
            }
            return m != set.neg;
        }
        
        private static boolean setTest(CharSet set, int x) {
            for (int[] r : set.ranges) if (x >= r[0] && x <= r[1]) return true;
            for (CharClass k : set.classes) if (classMatch(k.kind(), x) != k.neg()) return true;
            return false;
        }
        
        boolean alts(List<List<Item>> alts, int i, int[] end) {
            for (List<Item> seq : alts) {
                int[][] saved = save();
                if (seq(seq, i, end)) return true;
                caps = saved;
            }
            return false;
        }
        
        boolean seq(List<Item> seq, int i, int[] end) {
            int pos = i;
            for (Item it : seq) {
                int count = 0;
                while (count < it.max) {
                    boolean group = it.atom.op == Op.GROUP;
                    int[][] saved = group ? save() : null;
                    int[] e = {pos};
                    if (!once(it.atom, pos, e)) {
                        if (group) caps = saved;
                        break;
                    }
                    if (e[0] == pos) {
                        // An empty repetition would go on forever; it counts for any minimum left
                        count = Math.max(count + 1, it.min);
                        break;
                    }
                    pos = e[0];
                    count++;
                }
                if (count < it.min) return false;
            }
            end[0] = pos;
            return true;
        }
        
        boolean once(Node node, int i, int[] end) {
            int n = t.length;
            switch (node.op) {
                case LITERAL -> {
                    if (i < n && (t[i] == node.cp || (icase && lower(t[i]) == lower(node.cp)))) {
                        end[0] = i + 1;
                        return true;
                    }
                    return false;
                }
                case SET -> {
                    if (i < n && setMatch(node.set, t[i])) {
                        end[0] = i + 1;
                        return true;
                    }
                    return false;
                }
                case ANY -> {
                    if (i < n) {
                        end[0] = i + 1;
                        return true;
                    }
                    return false;
                }
                case START -> {
                    end[0] = i;
                    return i == 0;
                }
                case END -> {
                    end[0] = i;
                    return i == n;
                }
                case BOUNDARY -> {
                    end[0] = i;
                    return (i > 0 && isW(i - 1)) != isW(i);
                }
                case GROUP -> {
                    int[] e = {i};
                    if (!alts(node.alts, i, e)) return false;
                    if (node.capture >= 0) caps[node.capture] = new int[]{i, e[0]};
                    end[0] = e[0];
                    return true;
                }
                case LOOKAHEAD -> {
                    // Captures inside a lookahead are dropped
                    int[][] saved = save();
                    int[] e = {i};
                    boolean ok = alts(node.alts, i, e);
                    caps = saved;
                    end[0] = i;
                    return ok != node.neg;
                }
                case LOOKBEHIND -> {
                    int[] e = {0};
                    boolean ok = i > 0 && once(node.alts.getFirst().getFirst().atom, i - 1, e) && e[0] == i;
                    end[0] = i;
                    return ok != node.neg;
                }
            }
            return false;
        }
    }
    
    // ------------------------------------------------------------------ scan and sub
    
    /**
     * A piece of scanned text
     *
     * @param rule   the index of the rule that matched it, or -1 for text that no rule matched
     * @param start  where it starts in the text, in chars
     * @param end    where it ends
     * @param groups the [start, end) of each capture, or {-1, -1} for one that did not take part
     */
    public record Segment(int rule, int start, int end, int[][] groups) {}
    
    /**
     * Split text into matched and unmatched pieces. At each place the rules are tried in order and the first that
     * matches something wins; where none does, one codepoint is passed over
     */
    public static List<Segment> scan(String text, List<Pattern> rules) {
        int[] cps = text.codePoints().toArray();
        int[] offs = new int[cps.length + 1];
        for (int i = 0, at = 0; i < cps.length; i++) {
            offs[i] = at;
            at += Character.charCount(cps[i]);
        }
        offs[cps.length] = text.length();
        
        List<Segment> out = new ArrayList<>();
        int n = cps.length;
        int i = 0;
        int pending = 0;
        while (i < n) {
            boolean matched = false;
            for (int r = 0; r < rules.size(); r++) {
                Pattern rule = rules.get(r);
                int[][] groups = new int[rule.captures][];
                int end = rule.matchAt(cps, i, groups);
                if (end > i) {
                    if (pending < i) out.add(new Segment(-1, offs[pending], offs[i], new int[0][]));
                    int[][] chars = new int[groups.length][];
                    for (int g = 0; g < groups.length; g++) {
                        chars[g] = groups[g][0] < 0 ? new int[]{-1, -1} : new int[]{offs[groups[g][0]], offs[groups[g][1]]};
                    }
                    out.add(new Segment(r, offs[i], offs[end], chars));
                    i = end;
                    pending = i;
                    matched = true;
                    break;
                }
            }
            if (!matched) i++;
        }
        if (pending < n) out.add(new Segment(-1, offs[pending], offs[n], new int[0][]));
        return out;
    }
    
    /** Replace every match. The replacement takes %0 for the whole match, %1 to %9 for the groups, and %% for a % */
    public static String sub(String text, Pattern pattern, String replacement) {
        List<Object> pieces = new ArrayList<>();
        StringBuilder literal = new StringBuilder();
        for (int i = 0; i < replacement.length(); i++) {
            char c = replacement.charAt(i);
            if (c != '%') {
                literal.append(c);
                continue;
            }
            if (i + 1 >= replacement.length()) throw new TemplateException("invalid TTS norm replacement: dangling '%'");
            char e = replacement.charAt(++i);
            if (e == '%') {
                literal.append('%');
            } else if (e >= '0' && e <= '9') {
                int g = e - '0';
                if (g > pattern.groupCount()) throw new TemplateException("invalid TTS norm replacement: group %" + e + " does not exist");
                if (!literal.isEmpty()) pieces.add(literal.toString());
                literal.setLength(0);
                pieces.add(g);
            } else {
                throw new TemplateException("invalid TTS norm replacement: unknown escape '%" + e + "'");
            }
        }
        if (!literal.isEmpty()) pieces.add(literal.toString());
        
        StringBuilder out = new StringBuilder();
        for (Segment seg : scan(text, List.of(pattern))) {
            if (seg.rule() < 0) {
                out.append(text, seg.start(), seg.end());
                continue;
            }
            for (Object piece : pieces) {
                if (piece instanceof String s) {
                    out.append(s);
                } else {
                    int g = (Integer) piece;
                    if (g == 0) {
                        out.append(text, seg.start(), seg.end());
                    } else {
                        int[] range = seg.groups()[g - 1];
                        if (range[0] >= 0) out.append(text, range[0], range[1]);
                    }
                }
            }
        }
        return out.toString();
    }
    
    // ------------------------------------------------------------------ template functions
    
    /** Put the four functions into a render's context */
    static void install(Context ctx, Functions functions) {
        ctx.set("tts_norm_scan", new Value.FuncValue("tts_norm_scan", TtsNorm::scanBuiltin, null));
        ctx.set("tts_norm_sub", new Value.FuncValue("tts_norm_sub", args -> {
            args.ensureCount(3, 3);
            args.ensureVals(Value.Kind.STRING, Value.Kind.STRING, Value.Kind.STRING);
            JString text = args.pos(0).asString();
            String result = sub(text.str(), new Pattern(args.pos(1).asString().str()), args.pos(2).asString().str());
            return Value.of(new JString(result, text.commonMark()));
        }, null));
        ctx.set("tts_dict", new Value.FuncValue("tts_dict", args -> {
            args.ensureCount(2, 2);
            args.ensureVals(Value.Kind.STRING, Value.Kind.STRING);
            String name = args.pos(0).asString().str();
            Dictionary dict = functions.dictionaries().get(name);
            if (dict == null) throw new TemplateException("tts_dict: unknown dictionary '" + name + "'");
            String doc = dict.find(args.pos(1).asString().str());
            if (doc == null) return Value.NONE;
            Object json;
            try {
                json = ffm.llama.json.Json.parse(doc);
            } catch (IllegalArgumentException e) {
                throw new TemplateException("tts_dict: parse error in the value of '" + args.pos(1).asString().str() + "': " + e.getMessage());
            }
            return Value.fromJava(json, 0, 0);
        }, null));
        // None without a letter-to-sound model, or when it has no pronunciation
        ctx.set("tts_g2p", new Value.FuncValue("tts_g2p", args -> {
            args.ensureCount(1, 1);
            args.ensureVals(Value.Kind.STRING);
            String out = functions.g2p() == null ? "" : functions.g2p().apply(args.pos(0).asString().str());
            return out == null || out.isEmpty() ? Value.NONE : Value.of(out);
        }, null));
    }
    
    private static Value scanBuiltin(Args args) {
        args.ensureCount(2, 2);
        args.ensure(args.pos(0), Value.Kind.STRING);
        JString textValue = args.pos(0).asString();
        String text = textValue.str();
        int mark = textValue.commonMark();
        
        List<String> names = new ArrayList<>();
        List<Pattern> patterns = new ArrayList<>();
        Value rules = args.pos(1);
        if (rules.kind == Value.Kind.STRING) {
            names.add("match");
            patterns.add(new Pattern(rules.asString().str()));
        } else if (rules.isObject()) {
            for (Map.Entry<Value.Key, Value> e : rules.asObject().entrySet()) {
                if (e.getValue().kind != Value.Kind.STRING) throw new TemplateException("tts_norm_scan: rule pattern must be a string");
                names.add(e.getKey().value.asString().str());
                patterns.add(new Pattern(e.getValue().asString().str()));
            }
        } else if (rules.isArray()) {
            for (Value item : rules.asArray()) {
                if (!item.isArray() || item.asArray().size() != 2 || item.asArray().get(0).kind != Value.Kind.STRING
                        || item.asArray().get(1).kind != Value.Kind.STRING) {
                    throw new TemplateException("tts_norm_scan: each rule must be a [name, pattern] pair of strings");
                }
                names.add(item.asArray().get(0).asString().str());
                patterns.add(new Pattern(item.asArray().get(1).asString().str()));
            }
        } else {
            throw new TemplateException("tts_norm_scan: rules must be a string, a dict or a list of [name, pattern] pairs, got " + rules.type());
        }
        
        Value.ArrayValue out = new Value.ArrayValue();
        for (Segment seg : scan(text, patterns)) {
            Value.ArrayValue groups = new Value.ArrayValue();
            for (int[] g : seg.groups()) {
                // A group that did not take part is an empty string, so it renders as nothing and is false
                groups.items.add(Value.of(new JString(g[0] < 0 ? "" : text.substring(g[0], g[1]), mark)));
            }
            Value.ObjectValue obj = new Value.ObjectValue();
            obj.insert(Value.of("rule"), seg.rule() < 0 ? Value.NONE : Value.of(names.get(seg.rule())));
            obj.insert(Value.of("text"), Value.of(new JString(text.substring(seg.start(), seg.end()), mark)));
            obj.insert(Value.of("groups"), groups);
            out.items.add(obj);
        }
        return out;
    }
}
