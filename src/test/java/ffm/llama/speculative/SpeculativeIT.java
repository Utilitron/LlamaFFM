package ffm.llama.speculative;

import ffm.llama.IntegrationTestBase;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationResult;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.*;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class SpeculativeIT extends IntegrationTestBase {
    
    private static final ModelConfig CONFIG = ModelConfig.Builder.create().contextSize(512).batchSize(128).build();
    private static final String PROMPT = "one two three one two three one two three one two";
    
    private static LlamaModel model;
    
    @BeforeAll
    static void load() {
        model = new LlamaModel(resourceToPath(getTestModelPath()).toString(), CONFIG);
    }
    
    @AfterAll
    static void close() {
        if (model != null) model.close();
    }
    
    /** Generate twice, so that the second call continues where guesses stopped */
    private static List<String> generate(Drafter drafter, int first, int second) {
        try (LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context)
                     .sampler(LlamaSampler.SamplerConfig.greedy()).drafter(drafter, 8).build()) {
            session.prefill(model.tokenize(PROMPT, true, false));
            List<String> pieces = new ArrayList<>();
            GenerationResult result = session.generateWhile(pieces::add, first);
            assertEquals(first, result.generatedTokens());
            String text = String.join("", pieces);
            return List.of(text, session.generateToString(second));
        }
    }
    
    @Test
    @DisplayName("Should give the same text with guesses as without")
    void shouldGiveSameText() {
        List<String> plain = generate(null, 13, 20);
        assertEquals(plain, generate(new NgramDrafter(1, 1), 13, 20));
        try (DraftModelDrafter drafter = new DraftModelDrafter(model, model, CONFIG, 0)) {
            assertEquals(plain, generate(drafter, 13, 20));
            // The model guesses its own tokens
            assertEquals(1.0, drafter.getAcceptanceRate(), 0.2);
        }
    }
    
    @Test
    @DisplayName("Should stop when the callback says so")
    void shouldStop() {
        try (LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context)
                     .sampler(LlamaSampler.SamplerConfig.greedy()).drafter(new NgramDrafter(1, 1), 8).build()) {
            session.prefill(model.tokenize(PROMPT, true, false));
            int[] calls = {0};
            GenerationResult result = session.generateWhile(text -> ++calls[0] < 3, 50);
            assertEquals(3, calls[0]);
            assertEquals(3, result.generatedTokens());
            assertEquals(model.tokenize(PROMPT, true, false).length + 3, session.getCachePosition());
            assertEquals(session.getCachePosition() - 1, context.kvCache().getMaxSequencePosition(0));
        }
    }
}
