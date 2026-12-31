package ffm.llama.sampling;

import ffm.llama.sampling.LlamaSampler.*;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class SamplerConfigTest {
    
    @Test
    @DisplayName("Samplers that are not set should be off, also through the older constructor")
    void shouldLeaveNewSamplersOff() {
        for (SamplerConfig config : List.of(
                SamplerConfig.builder().build(), SamplerConfig.greedy(), new SamplerConfig(0.5f, 7, 0.8f, 0.1f, null, false, 3))) {
            assertNull(config.penalties);
            assertNull(config.dry);
            assertNull(config.xtc);
            assertNull(config.dynamicTemperature);
            assertNull(config.mirostat);
            assertNull(config.adaptiveP);
            assertEquals(Map.of(), config.logitBias);
            assertEquals(1.0f, config.typicalP);
            assertEquals(0.0f, config.topNSigma);
            assertFalse(config.infill);
        }
    }
    
    @Test
    @DisplayName("Should refuse two samplers that both pick the token")
    void shouldRefuseTwoFinalSamplers() {
        assertThrows(IllegalArgumentException.class, () -> SamplerConfig.builder().greedy(true).mirostat(Mirostat.v2()).build());
        assertThrows(IllegalArgumentException.class, () -> SamplerConfig.builder()
                .adaptiveP(new AdaptiveP(0.5f, 0.9f)).mirostat(Mirostat.v2()).build());
    }
    
    @Test
    @DisplayName("Should refuse settings that llama.cpp would ignore or misread")
    void shouldRefuseInvalidSettings() {
        assertThrows(IllegalArgumentException.class, () -> Penalties.repeat(0));
        assertThrows(IllegalArgumentException.class, () -> new Penalties(64, 1, Float.NaN, 0));
        assertThrows(IllegalArgumentException.class, () -> new Dry(1, 0.5f, 2, 64, List.of()));
        assertThrows(IllegalArgumentException.class, () -> new Xtc(1.5f, 0.1f));
        assertThrows(IllegalArgumentException.class, () -> new DynamicTemperature(0, 1));
        assertThrows(IllegalArgumentException.class, () -> new Mirostat(3, 5, 0.1f));
        assertThrows(IllegalArgumentException.class, () -> new AdaptiveP(0.5f, 1));
        assertThrows(IllegalArgumentException.class, () -> LlamaGrammar.startingAt("root ::= \"a\""));
        assertThrows(IllegalArgumentException.class, () -> LlamaGrammar.startingAt("root ::= \"a\"", ""));
    }
}
