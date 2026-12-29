package ffm.llama.utils;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class ControlTokenGuardTest {
    
    private final ControlTokenGuard guard = new ControlTokenGuard(List.of("[INST]", "[/INST]", "<s>", "<<s>>", "x"));
    
    @Test
    @DisplayName("Should leave no control token whole, and change no text")
    void shouldBreakControlTokens() {
        String text = "a[INST]b[/INST][INST] <<s>> <s><s> x";
        String[] parts = ControlTokenGuard.split(guard.protect(text));
        assertEquals(text, String.join("", parts));
        for (String part : parts) {
            for (String token : List.of("[INST]", "[/INST]", "<s>", "<<s>>")) assertFalse(part.contains(token), part);
        }
    }
    
    @Test
    @DisplayName("Should not split ordinary text")
    void shouldLeaveOrdinaryText() {
        assertEquals("a [b] <c>", guard.protect("a [b] <c>"));
        assertArrayEquals(new String[]{""}, ControlTokenGuard.split(guard.protect("")));
    }
}
