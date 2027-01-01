package ffm.llama.chat.peg;

import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * A trie of code points and tokens, used to find delimiters. A port of llama.cpp's {@code common_trie}.
 */
final class Trie {
    
    /** A code point, or a token when {@code token} is true */
    record Symbol(boolean token, int value) implements Comparable<Symbol> {
        static Symbol codepoint(int cpt) {
            return new Symbol(false, cpt);
        }
        
        static Symbol token(int id) {
            return new Symbol(true, id);
        }
        
        @Override
        public int compareTo(Symbol other) {
            if (token != other.token) return token ? 1 : -1;
            return Integer.compareUnsigned(value, other.value);
        }
    }
    
    /** One step through the input: the status from {@link Utf8}, the symbol and the bytes it covers */
    record Step(int status, Symbol symbol, int length) {}
    
    static final class Node {
        final TreeMap<Symbol, Integer> children = new TreeMap<>();
        int pattern = -1;
    }
    
    enum Match { NO_MATCH, PARTIAL_MATCH, COMPLETE_MATCH }
    
    final List<Node> nodes = new ArrayList<>();
    final TreeSet<Integer> tokens = new TreeSet<>();
    private int patterns;
    
    Trie() {
        nodes.add(new Node());
    }
    
    Trie(List<String> words) {
        this();
        for (String word : words) insert(word);
    }
    
    Step next(byte[] input, int[] tokenMap, int pos) {
        if (!tokens.isEmpty() && pos < tokenMap.length) {
            int id = tokenMap[pos];
            if (id >= 0 && tokens.contains(id)) {
                int end = pos + 1;
                while (end < tokenMap.length && tokenMap[end] < 0) end++;
                return new Step(Utf8.SUCCESS, Symbol.token(id), end - pos);
            }
        }
        long r = Utf8.decode(input, pos);
        return new Step(Utf8.status(r), Symbol.codepoint(Utf8.codepoint(r)), Utf8.length(r));
    }
    
    Match checkAt(byte[] input, int[] tokenMap, int start) {
        int current = 0;
        int pos = start;
        while (pos < input.length) {
            Step step = next(input, tokenMap, pos);
            if (step.status() != Utf8.SUCCESS) break;
            Integer child = nodes.get(current).children.get(step.symbol());
            if (child == null) return Match.NO_MATCH;
            current = child;
            pos += step.length();
            if (nodes.get(current).pattern >= 0) return Match.COMPLETE_MATCH;
        }
        return current != 0 ? Match.PARTIAL_MATCH : Match.NO_MATCH;
    }
    
    int insert(String word) {
        byte[] bytes = word.getBytes(StandardCharsets.UTF_8);
        List<Symbol> symbols = new ArrayList<>();
        int pos = 0;
        while (pos < bytes.length) {
            long r = Utf8.decode(bytes, pos);
            if (Utf8.status(r) != Utf8.SUCCESS) break;
            symbols.add(Symbol.codepoint(Utf8.codepoint(r)));
            pos += Utf8.length(r);
        }
        return insert(symbols);
    }
    
    int insert(List<Symbol> symbols) {
        int current = 0;
        for (Symbol symbol : symbols) current = extend(current, symbol);
        int pattern = mark(current, patterns);
        if (pattern == patterns) patterns++;
        return pattern;
    }
    
    int extend(int node, Symbol symbol) {
        if (symbol.token()) tokens.add(symbol.value());
        Integer child = nodes.get(node).children.get(symbol);
        if (child != null) return child;
        int created = nodes.size();
        nodes.add(new Node());
        nodes.get(node).children.put(symbol, created);
        return created;
    }
    
    /** Give the node a value unless it has one. Returns the node's value */
    int mark(int node, int value) {
        Node n = nodes.get(node);
        if (n.pattern < 0) n.pattern = value;
        return n.pattern;
    }
    
    /** An Aho-Corasick automaton over a trie. A port of llama.cpp's {@code common_aho_corasick} */
    static final class AhoCorasick {
        final Trie trie;
        final int[] fail;
        final int[] match;
        final TreeSet<Symbol> alphabet = new TreeSet<>();
        
        AhoCorasick(Trie trie) {
            this.trie = trie;
            List<Node> nodes = trie.nodes;
            int n = nodes.size();
            fail = new int[n];
            List<Integer> order = new ArrayList<>(n);
            ArrayDeque<Integer> queue = new ArrayDeque<>();
            queue.add(0);
            while (!queue.isEmpty()) {
                int u = queue.poll();
                order.add(u);
                for (Map.Entry<Symbol, Integer> e : nodes.get(u).children.entrySet()) {
                    int v = e.getValue();
                    if (u != 0) {
                        int f = fail[u];
                        while (f != 0 && !nodes.get(f).children.containsKey(e.getKey())) f = fail[f];
                        Integer it = nodes.get(f).children.get(e.getKey());
                        fail[v] = it != null && it != v ? it : 0;
                    }
                    queue.add(v);
                }
            }
            match = new int[n];
            Arrays.fill(match, -1);
            for (int u : order) {
                match[u] = nodes.get(u).pattern >= 0 ? nodes.get(u).pattern : (u != 0 ? match[fail[u]] : -1);
            }
            for (Node node : nodes) alphabet.addAll(node.children.keySet());
        }
        
        int states() {
            return trie.nodes.size();
        }
        
        boolean isTerminal(int state) {
            return match[state] >= 0;
        }
        
        int next(int state, Symbol symbol) {
            List<Node> nodes = trie.nodes;
            while (state != 0 && !nodes.get(state).children.containsKey(symbol)) state = fail[state];
            Integer it = nodes.get(state).children.get(symbol);
            return it != null ? it : 0;
        }
    }
}
