package ffm.llama.utils;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.assertEquals;

class Utf8StreamDecoderTest {
    
    @Test
    @DisplayName("Should rebuild text split at every byte")
    void shouldRebuildTextFromSingleBytes() {
        String text = "\uD83C\uDF89 \u6771\u4EAC \u0395\u03BB \u00F1and\u00FA end";
        Utf8StreamDecoder decoder = new Utf8StreamDecoder();
        StringBuilder result = new StringBuilder();
        for (byte b : text.getBytes(StandardCharsets.UTF_8)) {
            result.append(decoder.decode(new byte[]{b}));
        }
        assertEquals(text, result + decoder.finish());
    }
    
    @Test
    @DisplayName("Should replace a character that never completes, and be reusable")
    void shouldReplaceIncompleteCharacter() {
        Utf8StreamDecoder decoder = new Utf8StreamDecoder();
        assertEquals("a", decoder.decode(new byte[]{'a', (byte) 0xF0, (byte) 0x9F}));
        assertEquals("\uFFFD", decoder.finish());
        assertEquals("b", decoder.decode(new byte[]{'b'}));
        assertEquals("", decoder.finish());
    }
}
