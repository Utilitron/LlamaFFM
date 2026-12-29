package ffm.llama.utils;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;

/**
 * Decodes UTF-8 that arrives in pieces, such as generated tokens.
 * A character split across pieces is held back until its last byte arrives.
 */
public class Utf8StreamDecoder {
    
    private final CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPLACE)
            .onUnmappableCharacter(CodingErrorAction.REPLACE);
    private byte[] pending = new byte[0];
    
    /**
     * Decode the next piece
     *
     * @return the text completed by this piece, possibly empty
     */
    public String decode(byte[] piece) {
        return decode(piece, false);
    }
    
    /**
     * End the stream. An incomplete character becomes the replacement character.
     *
     * @return the remaining text, possibly empty
     */
    public String finish() {
        String rest = decode(new byte[0], true);
        decoder.reset();
        return rest;
    }
    
    private String decode(byte[] piece, boolean endOfInput) {
        ByteBuffer in = ByteBuffer.allocate(pending.length + piece.length).put(pending).put(piece).flip();
        // UTF-8 never decodes to more chars than it has bytes
        CharBuffer out = CharBuffer.allocate(in.remaining());
        decoder.decode(in, out, endOfInput);
        pending = new byte[in.remaining()];
        in.get(pending);
        return out.flip().toString();
    }
}
