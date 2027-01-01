package ffm.llama.training;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.enums.ModelFileType;
import ffm.llama.enums.TensorType;
import ffm.llama.model.LlamaModel;
import ffm.llama.model.ModelQuantizer;
import ffm.llama.model.TensorInitializer;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class ModelTrainerIT extends IntegrationTestBase {
    
    private static final ModelConfig WRITABLE = ModelConfig.Builder.create().useMmap(false).repackWeights(false).contextSize(256).build();
    private static final String TEXT = "The secret password of the blue castle is marmalade. ".repeat(80);
    
    @TempDir
    private Path dir;
    private final Path input = resourceToPath(getTestModelPath());
    
    private static TrainingConfig.Builder config() {
        return TrainingConfig.builder().epochs(2).learningRate(1e-3f).validationShare(0.25).threads(2);
    }
    
    private static boolean supported() {
        return LlamaBindings.has("llama_process") && LlamaBindings.has("llama_model_init_from_user");
    }
    
    @Test
    @DisplayName("Should train a model, lower its loss and save it")
    void shouldTrain() {
        Assumptions.assumeTrue(supported());
        AtomicInteger updates = new AtomicInteger();
        try (LlamaModel model = new LlamaModel(input.toString(), WRITABLE)) {
            int contextLength = model.getTrainContextSize();
            List<EpochResult> results = ModelTrainer.train(model, TEXT, config().progress((training, batch, batches, loss) -> {
                assertTrue(batch >= 1 && batch <= batches);
                updates.incrementAndGet();
            }).build());
            assertEquals(2, results.size());
            assertTrue(updates.get() >= 2);
            EpochResult first = results.get(0), second = results.get(1);
            assertTrue(Double.isFinite(first.trainingLoss()) && Double.isFinite(first.validationLoss()), first.toString());
            assertTrue(second.trainingLoss() < first.trainingLoss(), results.toString());
            assertTrue(second.validationAccuracy() >= 0 && second.validationAccuracy() <= 1);
            
            // The saved file keeps the model's own context length
            Path saved = dir.resolve("trained.gguf");
            model.save(saved);
            try (LlamaModel copy = new LlamaModel(saved.toString(), ModelConfig.Builder.create().contextSize(256).build())) {
                assertEquals(contextLength, copy.getTrainContextSize());
            }
        }
    }
    
    @Test
    @DisplayName("Should train a model with new weights, and only chosen tensors")
    void shouldTrainNewWeights() {
        Assumptions.assumeTrue(supported());
        try (LlamaModel model = LlamaModel.withNewWeights(input, TensorInitializer.normal(1, 0.02f), WRITABLE)) {
            assertFalse(model.getTensorTypes().isEmpty());
            assertTrue(model.getTensorTypes().values().stream().allMatch(type -> type == TensorType.F32));
            List<EpochResult> results = ModelTrainer.train(model, TEXT, config().validationShare(0)
                    .trainedTensors(name -> name.startsWith("output")).build());
            assertTrue(results.get(1).trainingLoss() < results.get(0).trainingLoss(), results.toString());
            assertTrue(Double.isNaN(results.get(0).validationLoss()));
        }
        
        // An exception in the initializer must not stop the program
        assertThrows(RuntimeException.class, () -> LlamaModel.withNewWeights(input, (name, shape) -> new float[1], WRITABLE).close());
    }
    
    @Test
    @DisplayName("Should refuse to train with builds that would stop the program")
    void shouldRefuseOldBuilds() {
        Assumptions.assumeFalse(LlamaBindings.has("llama_process"));
        try (LlamaModel model = new LlamaModel(input.toString(), WRITABLE)) {
            assertThrows(UnsupportedOperationException.class, () -> ModelTrainer.train(model, TEXT, config().build()));
        }
    }
    
    @Test
    @DisplayName("Should refuse models that cannot be trained")
    void shouldRefuse() {
        Assumptions.assumeTrue(supported());
        try (LlamaModel model = new LlamaModel(input.toString(), ModelConfig.Builder.create().useMmap(true).build())) {
            assertThrows(IllegalStateException.class, () -> ModelTrainer.train(model, TEXT, config().build()));
        }
        Path quantized = dir.resolve("q8.gguf");
        ModelQuantizer.quantize(input, quantized, ModelFileType.Q8_0);
        try (LlamaModel model = new LlamaModel(quantized.toString(), WRITABLE)) {
            assertThrows(IllegalArgumentException.class, () -> ModelTrainer.train(model, TEXT, config()
                    .trainedTensors(name -> name.endsWith("attn_q.weight")).build()));
            assertThrows(IllegalArgumentException.class, () -> ModelTrainer.train(model, "Too short", config().build()));
        }
        assertThrows(IllegalArgumentException.class, () -> TrainingConfig.builder().contextSize(300));
    }
}
