package ffm.llama.config;

import ffm.llama.IntegrationTestBase;
import ffm.llama.context.LlamaContext;
import ffm.llama.enums.*;
import ffm.llama.model.LlamaModel;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;

import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIf("modelAvailable")
class LoadingOptionsIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    private static final String PROMPT = "The quick brown fox jumps over the lazy dog";
    private final String path = resourceToPath(getTestModelPath()).toString();
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create().contextSize(512).batchSize(128);
    }
    
    private String generate(ModelConfig config) {
        try (LlamaModel model = new LlamaModel(path, config);
             LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
            session.prefill(model.tokenize(PROMPT, true, false));
            return session.generateToString(20);
        }
    }
    
    /** The scores of every token after the prompt. They show a change that is too small to alter the text. */
    private float[] nextTokenScores(ModelConfig config) {
        try (LlamaModel model = new LlamaModel(path, config);
             LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
            session.prefill(model.tokenize(PROMPT, true, false));
            return context.decoder().getLogitsIth(-1).reinterpret(4L * model.getVocabSize()).toArray(ValueLayout.JAVA_FLOAT);
        }
    }
    
    @Test
    @DisplayName("Settings for speed and memory should not change the output")
    void shouldKeepOutput() {
        String expected = generate(config().build());
        assertFalse(expected.isEmpty());
        for (ModelConfig.Builder builder : List.of(
                config().loadMode(LoadMode.DIRECT_IO), config().loadMode(LoadMode.AUTO).lazyMode(LazyMode.OFF).checkTensors(true),
                config().repackWeights(false).hostBuffers(false), config().physicalBatchSize(128).batchThreads(1),
                config().maxSequences(2).unifiedKvCache(true), config().fullSlidingWindowCache(false).offloadOperations(false))) {
            assertEquals(expected, generate(builder.build()));
        }
    }
    
    @Test
    @DisplayName("RoPE scaling should reach the model")
    void shouldScaleRope() {
        float[] expected = nextTokenScores(config().build());
        assertFalse(Arrays.equals(expected, nextTokenScores(config().ropeScaling(RopeScaling.linear(8)).build())));
        assertFalse(Arrays.equals(expected, nextTokenScores(config().ropeScaling(RopeScaling.yarn(8)).build())));
        // Linear scaling by 1 is no scaling, unless the model scales RoPE by itself: then it replaces that
        String ownScaling;
        try (LlamaModel model = new LlamaModel(path, config().build())) {
            ownScaling = model.getMetadata(model.getMetadata("general.architecture") + ".rope.scaling.type");
        }
        if (ownScaling == null || ownScaling.isEmpty() || ownScaling.equals("none")) {
            assertArrayEquals(expected, nextTokenScores(config().ropeScaling(RopeScaling.linear(1)).build()));
        }
    }
    
    @Test
    @DisplayName("Should report progress, and stop when the callback says so or fails")
    void shouldReportProgress() {
        List<Float> progress = new ArrayList<>();
        new LlamaModel(path, config().loadProgress(progress::add).build()).close();
        assertEquals(1.0f, progress.getLast());
        assertThrows(RuntimeException.class, () -> new LlamaModel(path, config().loadProgress(p -> false).build()));
        assertThrows(RuntimeException.class, () -> new LlamaModel(path, config().loadProgress(p -> {
            throw new IllegalStateException("test");
        }).build()));
    }
    
    @Test
    @DisplayName("Should override settings of every type in the model file")
    void shouldOverrideMetadata() {
        String architecture;
        try (LlamaModel model = new LlamaModel(path, config().build())) {
            architecture = model.getArchitecture().name();
        }
        ModelConfig config = config().metadataOverrides(Map.of(
                architecture + ".context_length", 1234,
                architecture + ".attention.layer_norm_rms_epsilon", 0.5f,
                "tokenizer.ggml.add_bos_token", true,
                "tokenizer.ggml.pre", "default")).build();
        try (LlamaModel model = new LlamaModel(path, config)) {
            assertEquals(1234, model.getTrainContextSize());
        }
        assertNotEquals(generate(config().build()), generate(config().metadataOverrides(
                Map.of(architecture + ".attention.layer_norm_rms_epsilon", 0.5f)).build()));
    }
    
    @Test
    @DisplayName("Should use the chosen pooling, and refuse to read an embedding from a reranker")
    void shouldApplyPooling() {
        assertNotEquals(List.of(embed(PoolingType.MEAN)), List.of(embed(PoolingType.LAST)));
        assertThrows(RuntimeException.class, () -> embed(PoolingType.RANK));
    }
    
    private String embed(PoolingType pooling) {
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(path, config().embeddings(true).poolingType(pooling).build(), 1);
            return java.util.Arrays.toString(service.embed(name, PROMPT));
        }
    }
}
