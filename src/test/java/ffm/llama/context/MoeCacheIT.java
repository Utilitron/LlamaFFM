package ffm.llama.context;

import ffm.llama.IntegrationTestBase;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.model.LlamaModel;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Needs a llama library with a GPU backend and a MoE model, named by LLAMA_TEST_MOE_MODEL_RESOURCE.
 */
class MoeCacheIT extends IntegrationTestBase {
    
    private static String modelPath;
    
    @BeforeAll
    static void findModel() {
        String resource = System.getenv("LLAMA_TEST_MOE_MODEL_RESOURCE");
        assumeTrue(resource != null && !resource.isBlank(),
                () -> "Skipping test: LLAMA_TEST_MOE_MODEL_RESOURCE is not set");
        modelPath = resourceToPath(resource).toString();
    }
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create()
                .gpuLayers(99)
                .offloadKvToGpu(true)
                .useMmap(false)
                .contextSize(128)
                .batchSize(32)
                .cpuThreads(1);
    }
    
    /**
     * Decode a few tokens and return what llama.cpp logged from loading the model to freeing it
     */
    private static String run(ModelConfig config) {
        PrintStream stderr = System.err;
        ByteArrayOutputStream log = new ByteArrayOutputStream();
        System.setErr(new PrintStream(log, true, StandardCharsets.UTF_8));
        LlamaBindings.enableLogging();
        try (LlamaModel model = new LlamaModel(modelPath, config);
             LlamaContext context = new LlamaContext(model)) {
            int[] tokens = model.tokenize("The experts are in RAM", true, false);
            for (int i = 0; i < tokens.length; i++) {
                try (LlamaBatch batch = LlamaBatch.forSingleToken(tokens[i], i, 0)) {
                    assertEquals(0, context.decoder().decode(batch));
                }
            }
        } finally {
            LlamaBindings.disableLogging();
            System.setErr(stderr);
        }
        return log.toString(StandardCharsets.UTF_8);
    }
    
    @Test
    @DisplayName("Should cache experts kept in RAM on the GPU")
    void shouldUseCache() {
        String log = run(config().cpuMoe(true).moeCacheMiB(1024).build());
        
        assertTrue(log.contains("MoE cache size ="), log);
        assertTrue(log.contains("hit rate ="), log);
    }
    
    @Test
    @DisplayName("Should apply the CPU share")
    void shouldApplyCpuShare() {
        String log = run(config().cpuMoe(true).moeCacheMiB(1024).moeCacheCpuShare(0.5f).build());
        
        assertTrue(log.contains("50% of the misses on the CPU"), log);
    }
    
    @Test
    @DisplayName("Should cache only the first layers when only those are in RAM")
    void shouldKeepFirstLayersInRam() {
        String log = run(config().cpuMoeLayers(1).moeCacheMiB(1024).build());
        
        assertTrue(log.contains(" 1 layers, "), log);
    }
    
    @Test
    @DisplayName("Should not use a cache by default")
    void shouldBeOffByDefault() {
        assertFalse(run(config().cpuMoe(true).build()).contains("MoE cache size ="));
    }
    
    @Test
    @DisplayName("Should reject a cache when no experts are kept in RAM")
    void shouldRejectCacheWithoutExpertsInRam() {
        ModelConfig withoutCpuMoe = config().moeCacheMiB(1024).build();
        ModelConfig withoutGpu = config().gpuLayers(0).cpuMoe(true).moeCacheMiB(1024).build();
        
        assertThrows(IllegalArgumentException.class, () -> run(withoutCpuMoe));
        assertThrows(IllegalArgumentException.class, () -> run(withoutGpu));
    }
}
