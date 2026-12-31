package ffm.llama.model;

import ffm.llama.config.ModelConfig;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests for the choice of expert tensors that {@link LlamaModel} keeps in RAM.
 */
class CpuExpertPatternTest {
    
    private static boolean matches(ModelConfig.Builder builder, String tensor) {
        return Pattern.compile(LlamaModel.cpuExpertPattern(builder.build())).matcher(tensor).find();
    }
    
    @Test
    @DisplayName("Should keep nothing in RAM by default")
    void shouldBeOffByDefault() {
        assertNull(LlamaModel.cpuExpertPattern(ModelConfig.createDefault()));
    }
    
    @Test
    @DisplayName("Should match the experts of all layers, and no other tensors")
    void shouldMatchAllExperts() {
        ModelConfig.Builder all = ModelConfig.Builder.create().cpuMoe(true).cpuMoeLayers(1);
        
        assertTrue(matches(all, "blk.0.ffn_up_exps.weight"));
        assertTrue(matches(all, "blk.47.ffn_gate_exps.weight"));
        assertTrue(matches(all, "blk.47.ffn_gate_up_exps.weight"));
        assertTrue(matches(all, "blk.47.ffn_down_chexps.weight"));
        assertFalse(matches(all, "blk.0.ffn_up.weight"));
        assertFalse(matches(all, "blk.0.ffn_gate_inp.weight"));
        assertFalse(matches(all, "blk.0.ffn_up_shexp.weight"));
    }
    
    @Test
    @DisplayName("Should match the experts of the first layers only")
    void shouldMatchFirstLayers() {
        ModelConfig.Builder first = ModelConfig.Builder.create().cpuMoeLayers(11);
        
        assertTrue(matches(first, "blk.0.ffn_up_exps.weight"));
        assertTrue(matches(first, "blk.10.ffn_up_exps.weight"));
        assertFalse(matches(first, "blk.11.ffn_up_exps.weight"));
        assertFalse(matches(first, "blk.100.ffn_up_exps.weight"));
    }
}
