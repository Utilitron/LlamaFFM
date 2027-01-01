package ffm.llama.multimodal;

import ffm.llama.IntegrationTestBase;
import ffm.llama.TestBuilds;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.json.Json;
import ffm.llama.model.LlamaModel;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The text normalization test needs a speech model whose {@code tts} template normalizes text with its own
 * dictionaries: set LLAMA_TEST_NORM_SPEECH_MODEL and LLAMA_TEST_NORM_SPEECH_MMPROJ to ggml-org's tiny-voca-GGUF or
 * Kokoro-82M-GGUF. The prompts must be the ones that llama.cpp's common_chat_get_tts_prompt gives, byte for byte.
 */
class SpeechNormalizationIT extends IntegrationTestBase {
    
    private static final String MODEL = System.getenv("LLAMA_TEST_NORM_SPEECH_MODEL");
    private static final String MMPROJ = System.getenv("LLAMA_TEST_NORM_SPEECH_MMPROJ");
    
    @Test
    @DisplayName("Should write the same speech prompts as llama.cpp, and speak them")
    @SuppressWarnings("unchecked")
    void shouldNormalizeLikeLlamaCpp() throws IOException {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No normalizing speech model given");
        TestBuilds.assumeArchitecture(Path.of(MODEL));
        Map<String, List<List<String>>> expected;
        try (InputStream in = getClass().getResourceAsStream("/chat/tts/llama-cpp-prompts.json")) {
            expected = (Map<String, List<List<String>>>) Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8));
        }
        ModelConfig config = ModelConfig.Builder.create().contextSize(4096).batchSize(512).build();
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            String name = model.getMetadata("general.name");
            List<List<String>> cases = expected.get(name);
            assertNotNull(cases, "No llama.cpp prompts for " + name);
            assertFalse(SpeechSynthesizer.dictionaries(model).isEmpty());
            try (SpeechSynthesizer tts = new SpeechSynthesizer(projector, context)) {
                for (List<String> c : cases) assertEquals(c.get(1), tts.prompt(c.get(0), "", ""), c.get(0));
                Speech speech = tts.speak(cases.getFirst().getFirst(), SpeechOptions.defaults().withSampling(0, 0, -1, 42));
                assertTrue(speech.duration() > 2 && speech.duration() < 20, "duration " + speech.duration());
            }
        }
    }
}
