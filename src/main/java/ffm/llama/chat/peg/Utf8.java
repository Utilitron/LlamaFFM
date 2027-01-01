package ffm.llama.chat.peg;

/**
 * Decodes one UTF-8 code point, the way llama.cpp's {@code common_parse_utf8_codepoint} does. The result packs the
 * status, the code point and the number of bytes into one {@code long}.
 */
final class Utf8 {
    
    static final int SUCCESS = 0;
    static final int INCOMPLETE = 1;
    static final int INVALID = 2;
    
    private Utf8() {}
    
    static int status(long result) {
        return (int) (result >>> 40);
    }
    
    static int codepoint(long result) {
        return (int) (result & 0xFFFFFFFFL) & 0x7FFFFFFF;
    }
    
    static int length(long result) {
        return (int) ((result >>> 32) & 0xFF);
    }
    
    private static long of(int status, int codepoint, int length) {
        return ((long) status << 40) | ((long) length << 32) | (codepoint & 0xFFFFFFFFL);
    }
    
    static long decode(byte[] input, int offset) {
        if (offset >= input.length) return of(INCOMPLETE, 0, 0);
        int b0 = input[offset] & 0xFF;
        if ((b0 & 0x80) == 0) return of(SUCCESS, b0, 1);
        if ((b0 & 0x40) == 0) return of(INVALID, 0, 1);
        int count;
        int value;
        if ((b0 & 0x20) == 0) {
            if (offset + 1 >= input.length) return of(INCOMPLETE, 0, 1);
            if ((input[offset + 1] & 0xC0) != 0x80) return of(INVALID, 0, 1);
            return of(SUCCESS, ((b0 & 0x1F) << 6) | (input[offset + 1] & 0x3F), 2);
        } else if ((b0 & 0x10) == 0) {
            count = 3;
            value = b0 & 0x0F;
        } else if ((b0 & 0x08) == 0) {
            count = 4;
            value = b0 & 0x07;
        } else {
            return of(INVALID, 0, 1);
        }
        // one byte at a time, so a bad byte is reported before a short input
        for (int i = 1; i < count; i++) {
            if (offset + i >= input.length) return of(INCOMPLETE, 0, i);
            if ((input[offset + i] & 0xC0) != 0x80) return of(INVALID, 0, i);
        }
        for (int i = 1; i < count; i++) value = (value << 6) | (input[offset + i] & 0x3F);
        return of(SUCCESS, value, count);
    }
    
    /** Decode bytes to a string, with each invalid or cut-off sequence, as {@link #decode} finds them, as U+FFFD */
    static String text(byte[] input, int start, int end) {
        StringBuilder out = new StringBuilder(end - start);
        int pos = start;
        while (pos < end) {
            long r = decode(input, pos);
            int length = Math.max(1, length(r));
            if (status(r) == SUCCESS && pos + length <= end) {
                out.appendCodePoint(codepoint(r));
            } else {
                out.append('\uFFFD');
                length = Math.min(length, end - pos);
            }
            pos += length;
        }
        return out.toString();
    }
}
