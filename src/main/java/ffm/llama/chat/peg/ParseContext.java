package ffm.llama.chat.peg;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * The input of a parse and its options. The input is UTF-8 bytes. Where the text came from special tokens, the token
 * map gives the token's id at the first byte of its text and -1 at every other byte.
 */
public final class ParseContext {
    
    /** The input may continue, so a parser that reaches its end asks for more instead of failing */
    public static final int LENIENT = 1;
    /** Print each step, a no-op kept for llama.cpp's flag values */
    public static final int DEBUG = 1 << 1;
    /** The input is complete, so a delimiter cut off at its end is text */
    public static final int COMPLETE = 1 << 2;
    
    final byte[] input;
    final int[] tokens;
    final int flags;
    final AstArena ast = new AstArena();
    int[] ruleDepth = new int[0];
    
    public ParseContext(String input, int flags) {
        this(input.getBytes(StandardCharsets.UTF_8), new int[0], flags);
    }
    
    /**
     * @param tokens Empty, or one entry per input byte
     */
    public ParseContext(byte[] input, int[] tokens, int flags) {
        if (tokens.length != 0 && tokens.length != input.length) {
            throw new IllegalArgumentException("the token map must have one entry per input byte");
        }
        this.input = input;
        this.tokens = tokens;
        this.flags = flags;
    }
    
    /** Marks the start of a piece that is no special token, so that a token before it ends there */
    private static final int PLAIN = Integer.MAX_VALUE;
    
    /** A context for text made of pieces. A piece that is a special token has its id, and any other piece has -1 */
    public static ParseContext ofPieces(String[] pieces, int[] ids, int flags) {
        byte[][] bytes = new byte[pieces.length][];
        int length = 0;
        for (int i = 0; i < pieces.length; i++) {
            bytes[i] = pieces[i].getBytes(StandardCharsets.UTF_8);
            length += bytes[i].length;
        }
        byte[] input = new byte[length];
        int[] tokens = new int[length];
        Arrays.fill(tokens, -1);
        int pos = 0;
        for (int i = 0; i < pieces.length; i++) {
            System.arraycopy(bytes[i], 0, input, pos, bytes[i].length);
            if (bytes[i].length > 0) tokens[pos] = ids[i] >= 0 ? ids[i] : PLAIN;
            pos += bytes[i].length;
        }
        return new ParseContext(input, tokens, flags);
    }
    
    public AstArena ast() {
        return ast;
    }
    
    public int length() {
        return input.length;
    }
    
    boolean lenient() {
        return (flags & LENIENT) != 0;
    }
    
    boolean complete() {
        return (flags & COMPLETE) != 0;
    }
    
    int token(int pos) {
        return pos < tokens.length ? tokens[pos] : -1;
    }
}
