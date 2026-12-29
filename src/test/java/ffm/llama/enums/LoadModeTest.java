package ffm.llama.enums;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class LoadModeTest {
    
    @Test
    @DisplayName("Should combine mmap and mlock settings into one mode")
    void shouldCombineMmapAndMlock() {
        assertEquals(LoadMode.MMAP, LoadMode.of(true, false));
        assertEquals(LoadMode.MMAP_MLOCK, LoadMode.of(true, true));
        assertEquals(LoadMode.MLOCK, LoadMode.of(false, true));
        assertEquals(LoadMode.NONE, LoadMode.of(false, false));
    }
    
    @Test
    @DisplayName("Should match the native llama_load_mode values")
    void shouldMatchNativeValues() {
        assertEquals(-1, LoadMode.AUTO.getValue());
        assertEquals(0, LoadMode.NONE.getValue());
        assertEquals(1, LoadMode.MMAP.getValue());
        assertEquals(2, LoadMode.MLOCK.getValue());
        assertEquals(3, LoadMode.MMAP_MLOCK.getValue());
        assertEquals(4, LoadMode.DIRECT_IO.getValue());
    }
}
