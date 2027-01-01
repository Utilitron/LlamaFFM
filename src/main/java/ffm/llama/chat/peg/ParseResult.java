package ffm.llama.chat.peg;

import java.util.List;

/**
 * The result of a parser at a position: whether it matched, the bytes it covers, the tree nodes it made and the
 * invalid UTF-8 it took in
 */
public record ParseResult(Type type, int start, int end, List<Integer> nodes, List<InvalidUtf8> invalidUtf8) {
    
    public enum Type { FAIL, SUCCESS, NEED_MORE_INPUT }
    
    /** A run of input bytes that do not decode as UTF-8 */
    public record InvalidUtf8(int pos, int length) {}
    
    static ParseResult of(Type type, int start) {
        return new ParseResult(type, start, start, List.of(), List.of());
    }
    
    static ParseResult of(Type type, int start, int end) {
        return new ParseResult(type, start, end, List.of(), List.of());
    }
    
    public boolean fail() {
        return type == Type.FAIL;
    }
    
    public boolean needMoreInput() {
        return type == Type.NEED_MORE_INPUT;
    }
    
    public boolean success() {
        return type == Type.SUCCESS;
    }
}
