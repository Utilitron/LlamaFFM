package ffm.llama.model;

import ffm.llama.IntegrationTestBase;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIf("modelAvailable")
class AdapterIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    private final String path = resourceToPath(getTestModelPath()).toString();
    
    @TempDir
    Path directory;
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create().contextSize(256).batchSize(128);
    }
    
    /** The scores of every token after a prompt, in an empty context */
    private static float[] scores(LlamaContext context) {
        LlamaModel model = context.getModel();
        try (GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
            session.reset();
            session.prefill(model.tokenize("The quick brown fox", true, false));
            return context.decoder().getLogitsIth(-1).reinterpret(4L * model.getVocabSize()).toArray(ValueLayout.JAVA_FLOAT);
        }
    }
    
    @Test
    @DisplayName("Should switch LoRA adapters on and off, also ones loaded after the context")
    void shouldApplyLora() throws IOException {
        try (LlamaModel model = new LlamaModel(path, config().build());
             LlamaContext context = new LlamaContext(model)) {
            float[] plain = scores(context);
            LoraAdapter adapter = model.loadLoraAdapter(writeLora(model));
            assertEquals("lora", adapter.getMetadata().get("adapter.type"));
            assertArrayEquals(new int[]{3, 4}, adapter.getInvocationTokens());
            assertArrayEquals(plain, scores(context));
            
            context.setLoraAdapters(Map.of(adapter, 1f));
            float[] changed = scores(context);
            assertFalse(Arrays.equals(plain, changed));
            context.setLoraAdapters(Map.of(adapter, 0.5f));
            assertFalse(Arrays.equals(changed, scores(context)));
            context.setLoraAdapters(Map.of());
            assertArrayEquals(plain, scores(context));
            
            assertThrows(IllegalArgumentException.class, () -> context.setLoraAdapters(Map.of(adapter, Float.NaN)));
            assertThrows(RuntimeException.class, () -> model.loadLoraAdapter(Path.of(path)));
            assertThrows(RuntimeException.class, () -> model.loadLoraAdapter(directory.resolve("missing.gguf")));
            try (LlamaModel other = new LlamaModel(path, config().build()); LlamaContext otherContext = new LlamaContext(other)) {
                assertThrows(IllegalArgumentException.class, () -> otherContext.setLoraAdapters(Map.of(adapter, 1f)));
            }
        }
    }
    
    @Test
    @DisplayName("Should steer with a control vector and switch it off")
    void shouldApplyControlVector() throws IOException {
        try (LlamaModel model = new LlamaModel(path, config().build());
             LlamaContext context = new LlamaContext(model)) {
            float[] plain = scores(context);
            Path file = writeControlVector(model);
            ControlVector vector = ControlVector.load(file);
            assertEquals(model.getEmbeddingSize(), vector.getEmbeddingSize());
            assertEquals(1, vector.getLastLayer());
            assertEquals(2f, vector.toArray(1)[1]);
            
            context.setControlVector(vector);
            assertFalse(Arrays.equals(plain, scores(context)));
            context.setControlVector(vector.plus(vector.times(-1)));
            assertArrayEquals(plain, scores(context), 0.001f);
            context.setControlVector(vector);
            context.setControlVector(null);
            assertArrayEquals(plain, scores(context));
            
            assertThrows(IllegalArgumentException.class, () -> context.setControlVector(vector, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> context.setControlVector(ControlVector.of(Map.of(1, new float[3]))));
            assertThrows(IOException.class, () -> ControlVector.load(Path.of(path)));
            Files.write(file, Arrays.copyOf(Files.readAllBytes(file), (int) Files.size(file) - 64));
            assertThrows(IOException.class, () -> ControlVector.load(file));
        }
    }
    
    @Test
    @DisplayName("Should apply the adapters of the configuration to each context")
    void shouldApplyConfiguredAdapters() throws IOException {
        Path lora, vector;
        float[] plain, withLora, withVector;
        try (LlamaModel model = new LlamaModel(path, config().build()); LlamaContext context = new LlamaContext(model)) {
            plain = scores(context);
            lora = writeLora(model);
            vector = writeControlVector(model);
            context.setLoraAdapters(Map.of(model.loadLoraAdapter(lora), 1f));
            withLora = scores(context);
            context.setLoraAdapters(Map.of());
            context.setControlVector(ControlVector.load(vector).times(0.5f));
            withVector = scores(context);
        }
        assertFalse(Arrays.equals(plain, withLora));
        try (LlamaModel model = new LlamaModel(path, config().loraAdapters(Map.of(lora, 1f)).build());
             LlamaContext context = new LlamaContext(model)) {
            assertArrayEquals(withLora, scores(context));
        }
        try (LlamaModel model = new LlamaModel(path, config().controlVectors(Map.of(vector, 0.5f)).build());
             LlamaContext context = new LlamaContext(model)) {
            assertArrayEquals(withVector, scores(context));
        }
        assertThrows(RuntimeException.class, () -> new LlamaModel(path, config().loraAdapters(Map.of(directory.resolve("missing"), 1f)).build()));
    }
    
    private Path writeLora(LlamaModel model) throws IOException {
        String architecture = model.getArchitecture().name();
        int feedForward = Integer.parseInt(model.getMetadata(architecture + ".feed_forward_length"));
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("general.type", "adapter");
        settings.put("general.architecture", architecture);
        settings.put("adapter.type", "lora");
        settings.put("adapter.lora.alpha", 1f);
        settings.put("adapter.alora.invocation_tokens", new int[]{3, 4});
        return writeGguf("lora.gguf", settings, Map.of(
                "blk.0.ffn_down.weight.lora_a", new long[]{feedForward, 1},
                "blk.0.ffn_down.weight.lora_b", new long[]{1, model.getEmbeddingSize()}));
    }
    
    private Path writeControlVector(LlamaModel model) throws IOException {
        return writeGguf("vector.gguf", Map.of("general.architecture", "controlvector"),
                Map.of("direction.1", new long[]{model.getEmbeddingSize()}));
    }
    
    /** Write a GGUF file whose tensors hold 1, 2, 3, 1, 2, 3 and so on */
    private Path writeGguf(String name, Map<String, Object> settings, Map<String, long[]> tensors) throws IOException {
        ByteBuffer out = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
        out.put("GGUF".getBytes(StandardCharsets.UTF_8)).putInt(3).putLong(tensors.size()).putLong(settings.size());
        settings.forEach((key, value) -> {
            putString(out, key);
            switch (value) {
                case String text -> putString(out.putInt(8), text);
                case Float number -> out.putInt(6).putFloat(number);
                case int[] list -> {
                    out.putInt(9).putInt(4).putLong(list.length);
                    for (int number : list) out.putInt(number);
                }
                default -> throw new IllegalArgumentException();
            }
        });
        long offset = 0;
        for (Map.Entry<String, long[]> tensor : tensors.entrySet()) {
            putString(out, tensor.getKey());
            out.putInt(tensor.getValue().length);
            for (long size : tensor.getValue()) out.putLong(size);
            out.putInt(0).putLong(offset);
            offset += align(4 * Arrays.stream(tensor.getValue()).reduce(1, (a, b) -> a * b));
        }
        out.position((int) align(out.position()));
        for (long[] shape : tensors.values()) {
            long count = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
            for (long i = 0; i < count; i++) out.putFloat(1 + i % 3);
            out.position((int) align(out.position()));
        }
        Path file = directory.resolve(name);
        Files.write(file, Arrays.copyOf(out.array(), out.position()));
        return file;
    }
    
    private static ByteBuffer putString(ByteBuffer out, String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        return out.putLong(bytes.length).put(bytes);
    }
    
    private static long align(long position) {
        return (position + 31) / 32 * 32;
    }
}
