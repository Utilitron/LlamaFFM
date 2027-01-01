package ffm.llama.chat.peg;

import ffm.llama.grammar.JsonSchema;

import java.util.ArrayList;
import java.util.List;

/**
 * The kinds of parser in a {@link PegArena}, one class each. Children are parser ids in the same arena.
 * A port of the parser structs in llama.cpp's {@code common/peg-parser.h}.
 */
sealed interface Op {
    
    int INVALID = -1;
    
    record Epsilon() implements Op {}
    
    record Start() implements Op {}
    
    record End() implements Op {}
    
    record Literal(byte[] literal, String text) implements Op {}
    
    record Token(int token, String piece) implements Op {}
    
    /** One token that is not one of the tokens */
    record TokenNot(int[] tokens) implements Op {}
    
    final class Sequence implements Op {
        final int[] children;
        
        Sequence(int[] children) {
            this.children = children;
        }
    }
    
    final class Choice implements Op {
        final int[] children;
        
        Choice(int[] children) {
            this.children = children;
        }
    }
    
    /** {@code max} is -1 for unbounded */
    final class Repetition implements Op {
        int child;
        final int min;
        final int max;
        
        Repetition(int child, int min, int max) {
            this.child = child;
            this.min = min;
            this.max = max;
        }
    }
    
    /** Positive lookahead */
    final class And implements Op {
        int child;
        
        And(int child) {
            this.child = child;
        }
    }
    
    /** Negative lookahead */
    final class Not implements Op {
        int child;
        
        Not(int child) {
            this.child = child;
        }
    }
    
    record Any() implements Op {}
    
    record Space() implements Op {}
    
    record Chars(String pattern, int[] ranges, boolean negated, int min, int max) implements Op {
        boolean matches(int codepoint) {
            boolean matches = false;
            for (int i = 0; i < ranges.length; i += 2) {
                if (Integer.compareUnsigned(codepoint, ranges[i]) >= 0 && Integer.compareUnsigned(codepoint, ranges[i + 1]) <= 0) {
                    matches = true;
                    break;
                }
            }
            return negated != matches;
        }
    }
    
    record StringContent(byte delimiter) implements Op {}
    
    /** A delimiter, and with {@code include} the rest parsed after it */
    final class Branch {
        int delimiter;
        int rest;
        
        Branch(int delimiter, int rest) {
            this.delimiter = delimiter;
            this.rest = rest;
        }
    }
    
    final class Until implements Op {
        final List<Branch> branches = new ArrayList<>();
        boolean include;
        boolean optional;
        int content = INVALID;
        Trie matcher;
    }
    
    final class Schema implements Op {
        int child;
        final String name;
        final JsonSchema.Node node;
        final boolean raw;
        
        Schema(int child, String name, JsonSchema.Node node, boolean raw) {
            this.child = child;
            this.name = name;
            this.node = node;
            this.raw = raw;
        }
    }
    
    final class Rule implements Op {
        final String name;
        int child;
        final boolean trigger;
        int start = INVALID;
        int rest = INVALID;
        
        Rule(String name, int child, boolean trigger) {
            this.name = name;
            this.child = child;
            this.trigger = trigger;
        }
    }
    
    record Ref(String name) implements Op {}
    
    final class Atomic implements Op {
        int child;
        
        Atomic(int child) {
            this.child = child;
        }
    }
    
    final class Tag implements Op {
        int child;
        final String tag;
        
        Tag(int child, String tag) {
            this.child = child;
            this.tag = tag;
        }
    }
    
    final class Gbnf implements Op {
        int child;
        final String grammar;
        
        Gbnf(int child, String grammar) {
            this.child = child;
            this.grammar = grammar;
        }
    }
}
