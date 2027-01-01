package ffm.llama.service;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.enums.PoolingType;
import ffm.llama.service.LlmService.RerankResult;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@EnabledIf("modelAvailable")
class RerankIT extends IntegrationTestBase {
    
    private static final List<String> DOCUMENTS = List.of(
            "The giant panda lives in the mountains of China.", "Bananas are rich in potassium.",
            "Paris is the capital and largest city of France.");
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    private final String path = resourceToPath(getTestModelPath()).toString();
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create().embeddings(true).contextSize(256).batchSize(256);
    }
    
    /** Any model gives a score, though only a reranking model gives a useful one */
    @Test
    @DisplayName("Should return every document once, best first, and the same each time")
    void shouldSortDocuments() {
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(path, config().poolingType(PoolingType.RANK).build(), 1);
            List<RerankResult> results = service.rerank(name, "capital of France", DOCUMENTS);
            assertEquals(List.of(0, 1, 2), results.stream().map(RerankResult::index).sorted().toList());
            for (int i = 1; i < results.size(); i++) assertTrue(results.get(i - 1).score() >= results.get(i).score());
            assertEquals(results, service.rerank(name, "capital of France", DOCUMENTS));
            assertEquals(List.of(), service.rerank(name, "capital of France", List.of()));
            assertThrows(IllegalArgumentException.class, () -> service.rerank(name, "word ".repeat(300), DOCUMENTS));
            assertThrows(RuntimeException.class, () -> service.embed(name, "text"));
        }
    }
    
    @Test
    @DisplayName("Should give one score for each label")
    void shouldClassify() {
        assumeTrue(LlamaBindings.has("llama_model_n_cls_out"));
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(path, config().poolingType(PoolingType.RANK).build(), 1);
            assertFalse(service.classify(name, "text").isEmpty());
        }
    }
    
    @Test
    @DisplayName("Should refuse a model that is not loaded for ranking")
    void shouldRefuseOtherModels() {
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(path, config().poolingType(PoolingType.MEAN).build(), 1);
            assertThrows(IllegalStateException.class, () -> service.rerank(name, "query", DOCUMENTS));
            assertThrows(IllegalStateException.class, () -> service.classify(name, "text"));
        }
    }
    
    /** {@code LLAMA_TEST_RERANK_MODEL} is the path of a reranking model */
    @Test
    @EnabledIfEnvironmentVariable(named = "LLAMA_TEST_RERANK_MODEL", matches = ".+")
    @DisplayName("A reranking model should find the right document")
    void shouldFindAnswer() {
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(System.getenv("LLAMA_TEST_RERANK_MODEL"), config().poolingType(PoolingType.RANK).build(), 1);
            assertEquals(2, service.rerank(name, "What is the capital of France?", DOCUMENTS).getFirst().index());
            assertEquals(0, service.rerank(name, "where do pandas live", DOCUMENTS).getFirst().index());
        }
    }
}
