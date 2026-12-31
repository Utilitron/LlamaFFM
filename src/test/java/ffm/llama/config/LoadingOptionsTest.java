package ffm.llama.config;

import ffm.llama.context.state.CachedContextState;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class LoadingOptionsTest {
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create();
    }
    
    @Test
    @DisplayName("Should refuse invalid settings")
    void shouldRefuseInvalidSettings() {
        assertThrows(IllegalArgumentException.class, () -> config().maxSequences(0));
        assertThrows(IllegalArgumentException.class, () -> config().physicalBatchSize(-1));
        assertThrows(IllegalArgumentException.class, () -> config().poolingType(null));
        assertThrows(IllegalArgumentException.class, () -> config().metadataOverrides(Map.of("key", List.of())));
        assertThrows(IllegalArgumentException.class, () -> config().metadataOverrides(Map.of("k".repeat(128), 1)));
        assertThrows(IllegalArgumentException.class, () -> config().metadataOverrides(Map.of("key", "ü".repeat(64))));
        assertThrows(IllegalArgumentException.class, () -> RopeScaling.yarn(0));
    }
    
    @Test
    @DisplayName("A saved state should not be used when the cache would differ")
    void shouldCompareCacheSettings() {
        CachedContextState state = new CachedContextState(new byte[0], config().build(), 0, "m", 0);
        assertTrue(state.isCompatibleWith("m", config().build()));
        assertTrue(state.isCompatibleWith("m", config().checkTensors(true).build()));
        assertFalse(state.isCompatibleWith("m", config().ropeScaling(RopeScaling.yarn(2)).build()));
        assertFalse(state.isCompatibleWith("m", config().maxSequences(2).build()));
        assertFalse(state.isCompatibleWith("m", config().metadataOverrides(Map.of("a", 1)).build()));
    }
}
