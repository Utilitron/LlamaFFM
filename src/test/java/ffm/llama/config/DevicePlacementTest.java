package ffm.llama.config;

import ffm.llama.config.ThreadPlacement.Priority;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class DevicePlacementTest {
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create();
    }
    
    @Test
    @DisplayName("Should refuse invalid settings")
    void shouldRefuseInvalidSettings() {
        assertThrows(IllegalArgumentException.class, () -> config().mainGpu(-1));
        assertThrows(IllegalArgumentException.class, () -> config().tensorSplit(1, -1));
        assertThrows(IllegalArgumentException.class, () -> config().tensorSplit(0, 0));
        assertThrows(IllegalArgumentException.class, () -> config().tensorSplit(Float.NaN));
        assertThrows(IllegalArgumentException.class, () -> config().tensorPlacement(Map.of("", "CPU")));
        assertThrows(IllegalArgumentException.class, () -> ThreadPlacement.onCores(512));
        assertThrows(IllegalArgumentException.class, () -> ThreadPlacement.onCores(-1));
        assertThrows(IllegalArgumentException.class, () -> new ThreadPlacement(Set.of(), false, Priority.LOW, 101));
        assertThrows(IllegalArgumentException.class, () -> new ThreadPlacement(Set.of(), false, null, 0));
    }
    
    @Test
    @DisplayName("Should tell all GPUs, no GPU and chosen GPUs apart")
    void shouldKeepDevices() {
        assertNull(config().build().getDevices());
        assertEquals(List.of(), config().devices().build().getDevices());
        assertEquals(List.of("CUDA1", "CUDA0"), config().devices("CUDA1", "CUDA0").build().getDevices());
    }
    
    @Test
    @DisplayName("Tensor placements should keep their order, since the first match counts")
    void shouldKeepPlacementOrder() {
        Map<String, String> placement = new LinkedHashMap<>();
        for (int i = 20; i > 0; i--) placement.put("blk\\." + i + "\\.", "CPU");
        assertEquals(List.copyOf(placement.keySet()), List.copyOf(config().tensorPlacement(placement).build().getTensorPlacement().keySet()));
    }
}
