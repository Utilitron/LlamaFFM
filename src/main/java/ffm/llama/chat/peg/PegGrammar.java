package ffm.llama.chat.peg;

import ffm.llama.chat.peg.Op.*;
import ffm.llama.grammar.JsonSchemaGrammar;

import java.util.*;

/**
 * Turns the parsers of a {@link PegArena} into GBNF rules. A port of {@code common_peg_arena::build_grammar} in
 * llama.cpp's {@code common/peg-parser.cpp}.
 * <p>
 * A lazy grammar only constrains what the trigger rules match. When those rules were built from a start and a rest,
 * the grammar scans the text for a start with an Aho-Corasick automaton and then constrains the rest.
 */
final class PegGrammar {
    
    private final PegArena arena;
    private final JsonSchemaGrammar.Builder builder;
    private final Set<String> reachableRules = new TreeSet<>();
    private final TreeSet<Integer> reachableTokens = new TreeSet<>();
    
    PegGrammar(PegArena arena, JsonSchemaGrammar.Builder builder) {
        this.arena = arena;
        this.builder = builder;
    }
    
    void build(boolean lazy) {
        List<Rule> triggerRules = new ArrayList<>();
        for (int id : arena.rules.values()) {
            if (arena.get(id) instanceof Rule rule && rule.trigger) triggerRules.add(rule);
        }
        triggerRules.sort(Comparator.comparing(r -> r.name));
        
        boolean scans = false;
        for (Rule rule : triggerRules) scans = scans || rule.start != Op.INVALID;
        if (scans) {
            for (Rule rule : triggerRules) {
                if (rule.start == Op.INVALID) throw new IllegalStateException("trigger rule without a start in a scanning grammar: " + rule.name);
            }
        }
        
        if (lazy && scans) {
            for (Rule rule : triggerRules) {
                collectReachable(rule.start);
                collectReachable(rule.rest);
            }
        } else if (lazy) {
            for (Rule rule : triggerRules) collectReachable(arena.rules.get(rule.name));
        } else {
            collectReachable(arena.root);
        }
        
        for (Map.Entry<String, Integer> entry : arena.rules.entrySet()) {
            if (!reachableRules.contains(entry.getKey())) continue;
            if (arena.get(entry.getValue()) instanceof Rule rule) builder.addRule(rule.name, gbnf(rule.child));
        }
        
        if (lazy && scans) {
            // the root scans for a trigger start and then constrains its rest
            Trie starts = new Trie();
            List<String> rests = new ArrayList<>();
            for (Rule rule : triggerRules) {
                int value = rests.size();
                rests.add(builder.addRule(rule.name + "-rest", gbnf(rule.rest)));
                for (int end : PegBuilder.insertDelimiter(starts, arena, rule.start, Set.of(0))) {
                    int owner = starts.mark(end, value);
                    if (owner != value) {
                        throw new IllegalStateException("trigger rules " + triggerRules.get(owner).name + " and " + rule.name + " must not share a start");
                    }
                }
            }
            builder.addRule("root", including("trigger", starts, rests, true));
        } else if (lazy) {
            List<String> names = new ArrayList<>();
            for (Rule rule : triggerRules) names.add(rule.name);
            builder.addRule("root", String.join(" | ", names));
        } else if (arena.root != Op.INVALID) {
            builder.addRule("root", gbnf(arena.root));
        }
    }
    
    private void collectReachable(int root) {
        Set<String> visited = new HashSet<>();
        ArrayDeque<Integer> work = new ArrayDeque<>();
        work.push(root);
        while (!work.isEmpty()) {
            int id = work.pop();
            switch (arena.get(id)) {
                case Token p -> reachableTokens.add(p.token());
                case TokenNot p -> {
                    for (int t : p.tokens()) reachableTokens.add(t);
                }
                case Until p -> {
                    // the delimiters name their tokens in the grammar
                    if (p.content != Op.INVALID) work.push(p.content);
                    for (Branch branch : p.branches) {
                        work.push(branch.delimiter);
                        if (branch.rest != Op.INVALID) work.push(branch.rest);
                    }
                }
                case Sequence p -> {
                    for (int child : p.children) work.push(child);
                }
                case Choice p -> {
                    for (int child : p.children) work.push(child);
                }
                case Repetition p -> work.push(p.child);
                case And p -> work.push(p.child);
                case Not p -> work.push(p.child);
                case Tag p -> work.push(p.child);
                case Atomic p -> work.push(p.child);
                case Gbnf p -> work.push(p.child);
                case Schema p -> work.push(p.child);
                case Rule p -> {
                    if (visited.add(p.name)) {
                        reachableRules.add(p.name);
                        work.push(p.child);
                    }
                }
                case Ref p -> work.push(arena.rule(p.name()));
                default -> {
                }
            }
        }
    }
    
    /** A raw string value is parsed by the child rather than constrained by the schema */
    private static boolean schemaDelegates(Schema s) {
        return s.node == null || (s.raw && s.node.mayBeString());
    }
    
    /** The parser under any tags, atomics and delegating schemas */
    private Op effective(int id) {
        while (true) {
            Op p = arena.get(id);
            if (p instanceof Tag tag) {
                id = tag.child;
            } else if (p instanceof Atomic atomic) {
                id = atomic.child;
            } else if (p instanceof Schema schema && schemaDelegates(schema)) {
                id = schema.child;
            } else {
                return p;
            }
        }
    }
    
    private static String repetition(String child, int min, int max) {
        if (min == 0 && max == 1) return child + "?";
        if (min == 0 && max == -1) return child + "*";
        if (min == 1 && max == -1) return child + "+";
        if (max == -1) return child + "{" + min + ",}";
        if (min == max) return min == 1 ? child : child + "{" + min + "}";
        return child + "{" + min + "," + max + "}";
    }
    
    private String gbnf(int id) {
        Op parser = arena.get(id);
        return switch (parser) {
            case Epsilon e -> "";
            case Start s -> "";
            case End e -> "";
            case Literal p -> JsonSchemaGrammar.formatLiteral(p.text());
            case Token p -> "<[" + p.token() + "]>";
            case TokenNot p -> tokenSet(Arrays.stream(p.tokens()).boxed().toList(), true);
            case Sequence p -> {
                StringBuilder s = new StringBuilder();
                for (int child : p.children) {
                    String childGbnf = gbnf(child);
                    if (childGbnf.isEmpty()) continue;
                    if (!s.isEmpty()) s.append(' ');
                    Op childParser = effective(child);
                    if (childParser instanceof Choice || childParser instanceof Sequence) {
                        s.append('(').append(childGbnf).append(')');
                    } else {
                        s.append(childGbnf);
                    }
                }
                yield s.toString();
            }
            case Choice p -> {
                StringBuilder s = new StringBuilder();
                for (int child : p.children) {
                    if (!s.isEmpty()) s.append(" | ");
                    String childGbnf = gbnf(child);
                    if (effective(child) instanceof Choice) {
                        s.append('(').append(childGbnf).append(')');
                    } else {
                        s.append(childGbnf);
                    }
                }
                yield s.toString();
            }
            case Repetition p -> {
                String child = gbnf(p.child);
                Op childParser = effective(p.child);
                if (childParser instanceof Choice || childParser instanceof Sequence) child = "(" + child + ")";
                yield repetition(child, p.min, p.max);
            }
            // lookahead has no GBNF
            case And p -> "";
            case Not p -> "";
            case Any a -> ".";
            case Space s -> "space";
            case Chars p -> repetition(p.pattern(), p.min(), p.max());
            case StringContent p -> {
                String delim = String.valueOf((char) p.delimiter());
                yield "( [^" + delim + "\\\\] | \"\\\\\" ( [" + delim + "\\\\/ bfnrt] | \"u\" [0-9a-fA-F]{4} ) )*";
            }
            case Until p -> {
                String prefix = "until-" + id;
                if (!p.include) {
                    if (p.branches.isEmpty()) yield ".*";
                    yield excluding(prefix, p.matcher);
                }
                List<String> rests = new ArrayList<>();
                for (int b = 0; b < p.branches.size(); b++) {
                    int rest = p.branches.get(b).rest;
                    rests.add(rest == Op.INVALID ? "" : builder.addRule(prefix + "-rest-" + b, gbnf(rest)));
                }
                yield including(prefix, p.matcher, rests, p.optional);
            }
            case Schema p -> schemaDelegates(p) ? gbnf(p.child) : builder.addSchema(p.name, p.node);
            case Rule p -> p.name;
            case Ref p -> p.name();
            case Tag p -> gbnf(p.child);
            case Atomic p -> gbnf(p.child);
            case Gbnf p -> p.grammar;
        };
    }
    
    // ============================================================================
    // AUTOMATA
    // ============================================================================
    
    private static String escapeClassChar(int c) {
        if (c == '-' || c == ']' || c == '[' || c == '\\') return "\\" + (char) c;
        if (c == '\n') return "\\n";
        if (c == '\t') return "\\t";
        if (c == '\r') return "\\r";
        if (c >= 0x20 && c <= 0x7E) return String.valueOf((char) c);
        if (Integer.compareUnsigned(c, 0xFF) <= 0) return String.format("\\x%02X", c);
        if (Integer.compareUnsigned(c, 0xFFFF) <= 0) return String.format("\\u%04X", c);
        return String.format("\\U%08X", c);
    }
    
    private static String charClass(List<Integer> chars, boolean negate) {
        StringBuilder s = new StringBuilder(negate ? "[^" : "[");
        for (int c : chars) s.append(escapeClassChar(c));
        return s.append(']').toString();
    }
    
    /** A token set such as {@code <[1,5-9]>}, with consecutive ids as ranges */
    private static String tokenSet(List<Integer> tokens, boolean negate) {
        StringBuilder s = new StringBuilder(negate ? "!<[" : "<[");
        for (int i = 0; i < tokens.size(); ) {
            int j = i;
            while (j + 1 < tokens.size() && tokens.get(j + 1) == tokens.get(j) + 1) j++;
            if (i != 0) s.append(',');
            s.append(tokens.get(i));
            if (j > i) s.append('-').append(tokens.get(j));
            i = j + 1;
        }
        return s.append("]>").toString();
    }
    
    /** The symbols on some transitions of a state, code points and tokens kept apart */
    private static final class Symbols {
        final List<Integer> chars = new ArrayList<>();
        final List<Integer> tokens = new ArrayList<>();
        
        void add(Trie.Symbol symbol) {
            (symbol.token() ? tokens : chars).add(symbol.value());
        }
        
        /** One alternative for the code points and one for the tokens, each followed by next if it is not empty */
        List<String> alternatives(String next) {
            List<String> alts = new ArrayList<>();
            String tail = next.isEmpty() ? "" : " " + next;
            if (!chars.isEmpty()) alts.add(charClass(chars, false) + tail);
            if (!tokens.isEmpty()) alts.add(tokenSet(tokens, false) + tail);
            return alts;
        }
    }
    
    private interface StateRule {
        String build(TreeMap<Integer, Symbols> completingTo, TreeMap<Integer, Symbols> buckets, String fallback);
    }
    
    private static String stateName(String prefix, int s) {
        if (s == 0) return prefix;
        String num = String.valueOf(s);
        return prefix + "-" + (num.length() == 1 ? "0" + num : num);
    }
    
    private String automaton(String prefix, Trie.AhoCorasick ac, StateRule buildRule) {
        // with only tokens in the alphabet, the grammar can step a whole token at a time
        boolean tokenOnly = true;
        for (Trie.Symbol symbol : ac.alphabet) tokenOnly = tokenOnly && symbol.token();
        
        for (int q = 0; q < ac.states(); q++) {
            if (ac.isTerminal(q)) continue;
            TreeMap<Integer, Symbols> buckets = new TreeMap<>();
            TreeMap<Integer, Symbols> completingTo = new TreeMap<>();
            Symbols specific = new Symbols();
            for (Trie.Symbol symbol : ac.alphabet) {
                int d = ac.next(q, symbol);
                if (ac.isTerminal(d)) {
                    completingTo.computeIfAbsent(d, k -> new Symbols()).add(symbol);
                    specific.add(symbol);
                } else if (d != 0) {
                    buckets.computeIfAbsent(d, k -> new Symbols()).add(symbol);
                    specific.add(symbol);
                }
            }
            // every other symbol goes back to the start
            String fallback;
            if (tokenOnly) {
                fallback = tokenSet(specific.tokens, true);
            } else {
                fallback = specific.chars.isEmpty() ? "." : charClass(specific.chars, true);
                // char rules never match a token named by a token rule, so allow the other named tokens by name
                List<Integer> others = new ArrayList<>();
                for (int token : reachableTokens) if (!specific.tokens.contains(token)) others.add(token);
                if (!others.isEmpty()) fallback = "(" + fallback + " | " + tokenSet(others, false) + ")";
            }
            fallback += " " + stateName(prefix, 0);
            builder.addRule(stateName(prefix, q), buildRule.build(completingTo, buckets, fallback));
        }
        return stateName(prefix, 0);
    }
    
    /** Strings that contain none of the trie's strings: the complement of an Aho-Corasick automaton */
    private String excluding(String prefix, Trie trie) {
        Trie.AhoCorasick ac = new Trie.AhoCorasick(trie);
        return automaton(prefix, ac, (completingTo, buckets, fallback) -> {
            // every state accepts and completing symbols get no alternative, so a forbidden string never matches
            StringBuilder rhs = new StringBuilder("|");
            for (Map.Entry<Integer, Symbols> e : buckets.entrySet()) {
                for (String alt : e.getValue().alternatives(stateName(prefix, e.getKey()))) rhs.append(' ').append(alt).append(" |");
            }
            rhs.append(' ').append(fallback);
            return rhs.toString();
        });
    }
    
    /** Text up to the first of the trie's patterns, then the rest rule of that pattern's value */
    private String including(String prefix, Trie trie, List<String> rests, boolean optional) {
        Trie.AhoCorasick ac = new Trie.AhoCorasick(trie);
        return automaton(prefix, ac, (completingTo, buckets, fallback) -> {
            List<String> alts = new ArrayList<>();
            Symbols terminating = new Symbols();
            for (Map.Entry<Integer, Symbols> e : completingTo.entrySet()) {
                // every pattern ending at the match state, the longest and the ones reached by suffix links
                List<String> rest = new ArrayList<>();
                boolean terminal = false;
                for (int s = e.getKey(); s != 0; s = ac.fail[s]) {
                    int pattern = trie.nodes.get(s).pattern;
                    if (pattern < 0) continue;
                    if (rests.get(pattern).isEmpty()) terminal = true;
                    else if (!rest.contains(rests.get(pattern))) rest.add(rests.get(pattern));
                }
                if (!rest.isEmpty()) {
                    alts.addAll(e.getValue().alternatives(rest.size() == 1 ? rest.get(0) : "(" + String.join(" | ", rest) + ")"));
                }
                if (terminal) {
                    terminating.chars.addAll(e.getValue().chars);
                    terminating.tokens.addAll(e.getValue().tokens);
                }
            }
            alts.addAll(terminating.alternatives(""));
            for (Map.Entry<Integer, Symbols> e : buckets.entrySet()) alts.addAll(e.getValue().alternatives(stateName(prefix, e.getKey())));
            // every other symbol keeps scanning from the start state
            alts.add(fallback);
            return (optional ? "| " : "") + String.join(" | ", alts);
        });
    }
}
