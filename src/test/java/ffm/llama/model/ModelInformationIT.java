package ffm.llama.model;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LibraryInfo;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ModelInformationIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    @Test
    @DisplayName("Should describe the loaded library")
    void shouldDescribeLibrary() {
        LibraryInfo info = LibraryInfo.read();
        assertFalse(info.version().isBlank());
        assertFalse(info.systemInfo().isBlank());
        assertTrue(info.maxDevices() > 0);
        assertTrue(info.maxParallelSequences() > 0);
    }
    
    @Test
    @EnabledIf("modelAvailable")
    @DisplayName("Should read what the model file says about the model")
    void shouldDescribeModel() {
        try (LlamaModel model = new LlamaModel(resourceToPath(getTestModelPath()).toString())) {
            Map<String, String> metadata = model.getMetadata();
            ModelArchitecture architecture = model.getArchitecture();
            assertEquals(metadata.get("general.architecture"), architecture.name());
            assertEquals(metadata.get(architecture.name() + ".attention.head_count"), String.valueOf(architecture.headCount()));
            assertNull(model.getMetadata("no.such.key"));
            // Longer than the first buffer
            assertEquals(model.getChatTemplate(), metadata.get("tokenizer.chat_template"));
            
            assertTrue(architecture.hasDecoder());
            assertFalse(architecture.quantization().isBlank());
            assertEquals(model.getEmbeddingSize(), architecture.outputEmbeddingSize());
            
            SpecialTokens tokens = model.getSpecialTokens();
            assertEquals(model.getEosToken(), tokens.eos());
            assertTrue(model.isControlToken(tokens.eos()));
            assertFalse(model.isControlToken(model.tokenize("a", false, false)[0]));
            assertThrows(IllegalArgumentException.class, () -> model.getTokenScore(-1));
            assertDoesNotThrow(() -> model.recommendedSampling().build());
        }
    }
}
