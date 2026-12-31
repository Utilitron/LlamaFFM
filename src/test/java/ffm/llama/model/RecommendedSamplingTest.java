package ffm.llama.model;

import ffm.llama.sampling.LlamaSampler.SamplerConfig;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class RecommendedSamplingTest {
    
    @Test
    @DisplayName("Should use the settings the model recommends and keep the defaults for the rest")
    void shouldApplyRecommendations() {
        SamplerConfig config = LlamaModel.recommendedSampling(Map.of(
                "general.sampling.temp", "0.600000", "general.sampling.top_k", "20",
                "general.sampling.xtc_probability", "0.5", "general.sampling.penalty_repeat", "1.05")).build();
        assertEquals(0.6f, config.temperature);
        assertEquals(20, config.topK);
        assertEquals(SamplerConfig.builder().build().topP, config.topP);
        assertEquals(0.1f, config.xtc.threshold());
        assertEquals(64, config.penalties.lastN());
        assertNull(config.mirostat);
        assertFalse(config.greedy);
    }
    
    @Test
    @DisplayName("Should treat a temperature of 0 as greedy, except with Mirostat")
    void shouldHandleZeroTemperature() {
        assertTrue(LlamaModel.recommendedSampling(Map.of("general.sampling.temp", "0")).build().greedy);
        SamplerConfig mirostat = LlamaModel.recommendedSampling(
                Map.of("general.sampling.temp", "0", "general.sampling.mirostat", "2")).build();
        assertEquals(2, mirostat.mirostat.version());
        assertFalse(mirostat.greedy);
    }
}
