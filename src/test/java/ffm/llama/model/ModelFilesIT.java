package ffm.llama.model;

import ffm.llama.IntegrationTestBase;
import ffm.llama.config.ModelConfig;
import ffm.llama.config.QuantizeConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.enums.ModelFileType;
import ffm.llama.enums.TensorType;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class ModelFilesIT extends IntegrationTestBase {
    
    private static final ModelConfig CONFIG = ModelConfig.Builder.create().contextSize(128).batchSize(64).build();
    
    @TempDir
    private Path dir;
    private final Path input = resourceToPath(getTestModelPath());
    
    private static String generate(LlamaModel model) {
        try (LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context)
                     .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
            session.prefill(model.tokenize("The quick brown fox", true, false));
            return session.generateToString(8);
        }
    }
    
    private String generate(Path path) {
        try (LlamaModel model = new LlamaModel(path.toString(), CONFIG)) {
            return generate(model);
        }
    }
    
    @Test
    @DisplayName("Should quantize a model with changed metadata")
    void shouldQuantize() throws IOException {
        Path output = dir.resolve("small.gguf");
        ModelQuantizer.quantize(input, output, QuantizeConfig.builder(ModelFileType.Q8_0).allowRequantize(true).threads(2)
                .metadataOverrides(Map.of("general.name", "Smaller")).tensorTypes(Map.of("ffn_down", TensorType.F16)).build());
        try (LlamaModel model = new LlamaModel(output.toString(), CONFIG)) {
            assertEquals("Smaller", model.getMetadata("general.name"));
            assertTrue(model.getArchitecture().quantization().contains("Q8_0"), model.getArchitecture().quantization());
            generate(model);
        }
        
        // Never write over a file
        byte[] before = Files.readAllBytes(output);
        assertThrows(UncheckedIOException.class, () -> ModelQuantizer.quantize(input, output, ModelFileType.Q8_0));
        assertArrayEquals(before, Files.readAllBytes(output));
    }
    
    @Test
    @DisplayName("Should copy a model, and write nothing when stopped or for a dry run")
    void shouldCopy() throws IOException {
        Path copy = dir.resolve("copy.gguf");
        QuantizeConfig.Builder config = QuantizeConfig.builder(ModelFileType.F16).copyOnly(true);
        ModelQuantizer.quantize(input, copy, config.dryRun(true).build());
        assertFalse(Files.exists(copy));
        ModelQuantizer.quantize(input, copy, config.dryRun(false).build());
        assertEquals(generate(input), generate(copy));
        
        Path split = dir.resolve("split");
        ModelQuantizer.quantize(input, split, config.keepSplit(true).build());
        assertEquals(generate(input), generate(Path.of(LlamaModel.splitPath(split.toString(), 1, 1))));
        
        Path stopped = dir.resolve("stopped.gguf");
        try {
            ModelQuantizer.quantize(input, stopped, config.keepSplit(false).abortCheck(() -> true).build());
            fail("Not stopped");
        } catch (UnsupportedOperationException e) {
            // Older builds cannot stop
        } catch (RuntimeException e) {
            assertTrue(e.getMessage().startsWith("Failed to quantize"), e.getMessage());
        }
        assertFalse(Files.exists(stopped));
        assertThrows(UncheckedIOException.class, () -> ModelQuantizer.quantize(dir.resolve("missing"), stopped, ModelFileType.Q8_0));
    }
    
    @Test
    @DisplayName("Should save a loaded model")
    void shouldSave() {
        Path output = dir.resolve("saved.gguf");
        try (LlamaModel model = new LlamaModel(input.toString(), CONFIG)) {
            assertThrows(IllegalStateException.class, () -> model.save(output));
        }
        try (LlamaModel model = new LlamaModel(input.toString(),
                ModelConfig.Builder.create().contextSize(128).batchSize(64).repackWeights(false).build())) {
            model.save(output);
            assertEquals(generate(model), generate(output));
            assertThrows(UncheckedIOException.class, () -> model.save(output));
            assertThrows(UncheckedIOException.class, () -> model.save(dir.resolve("missing").resolve("saved.gguf")));
        }
    }
    
    @Test
    @DisplayName("Should load a model inside a larger file")
    void shouldLoadPartOfFile() throws IOException {
        Path larger = dir.resolve("larger.bin");
        try (OutputStream out = Files.newOutputStream(larger)) {
            out.write(new byte[4096]);
            Files.copy(input, out);
        }
        try (LlamaModel model = LlamaModel.fromPartOfFile(larger, 4096, CONFIG)) {
            assertEquals(generate(input), generate(model));
            assertEquals(Files.size(input), model.getModelSizeBytes());
        }
        assertThrows(RuntimeException.class, () -> LlamaModel.fromPartOfFile(larger, 64, CONFIG));
        assertThrows(RuntimeException.class, () -> LlamaModel.fromPartOfFile(dir.resolve("missing"), 64, CONFIG));
    }
    
    @Test
    @DisplayName("Should name the files of a split model")
    void shouldNameSplits() {
        assertEquals("models/a-00002-of-00004.gguf", LlamaModel.splitPath("models/a", 2, 4));
        assertEquals(Optional.of("models/a"), LlamaModel.splitPrefix("models/a-00002-of-00004.gguf", 2, 4));
        assertEquals(Optional.empty(), LlamaModel.splitPrefix("models/a-00002-of-00004.gguf", 1, 4));
        assertThrows(IllegalArgumentException.class, () -> LlamaModel.splitPath("a", 0, 4));
    }
    
    @Test
    @DisplayName("Should read the old importance matrix format")
    void shouldReadImportanceMatrix() throws IOException {
        byte[] name = "blk.0.ffn_down.weight".getBytes(StandardCharsets.UTF_8);
        ByteBuffer file = ByteBuffer.allocate(4 + 4 + name.length + 8 + 8).order(ByteOrder.LITTLE_ENDIAN);
        file.putInt(1).putInt(name.length).put(name).putInt(2).putInt(2).putFloat(4).putFloat(6);
        Path path = Files.write(dir.resolve("old.dat"), file.array());
        assertArrayEquals(new float[]{2, 3}, ImportanceMatrix.load(path).values().get("blk.0.ffn_down.weight"));
        
        Path broken = Files.write(dir.resolve("broken.dat"), List.of("This is not a matrix"));
        assertThrows(IOException.class, () -> ImportanceMatrix.load(broken));
        assertThrows(IOException.class, () -> ImportanceMatrix.load(input));
    }
}
