package ffm.llama.model;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.config.ThreadPlacement;
import ffm.llama.context.LlamaContext;
import ffm.llama.enums.DeviceType;
import ffm.llama.enums.SplitMode;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIf("modelAvailable")
class ComputeDeviceIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    private final String path = resourceToPath(getTestModelPath()).toString();
    
    private static ModelConfig.Builder config() {
        return ModelConfig.Builder.create().contextSize(512).batchSize(128);
    }
    
    private String generate(ModelConfig config) {
        try (LlamaModel model = new LlamaModel(path, config)) {
            return generate(model);
        }
    }
    
    private static String generate(LlamaModel model) {
        try (LlamaContext context = new LlamaContext(model);
             GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
            session.prefill(model.tokenize("The quick brown fox jumps over the lazy dog", true, false));
            return session.generateToString(20);
        }
    }
    
    private static String rootMessage(Throwable t) {
        while (t.getCause() != null) t = t.getCause();
        return t.getMessage();
    }
    
    @Test
    @DisplayName("Should list the CPU with its memory")
    void shouldListCpu() {
        ComputeDevice cpu = ComputeDevice.list().stream().filter(device -> device.type() == DeviceType.CPU).findFirst().orElseThrow();
        assertEquals("CPU", cpu.name());
        assertFalse(cpu.description().isBlank());
        assertTrue(cpu.totalMemory() > 0 && cpu.freeMemory() <= cpu.totalMemory());
    }
    
    @Test
    @DisplayName("Should explain which devices exist when a name is wrong")
    void shouldRefuseUnknownDevices() {
        for (ModelConfig.Builder builder : List.of(config().devices("GPU99"), config().tensorPlacement(Map.of("ffn", "GPU99")))) {
            assertTrue(rootMessage(assertThrows(RuntimeException.class, () -> new LlamaModel(path, builder.build()))).contains("Available: ["));
        }
        assertTrue(rootMessage(assertThrows(RuntimeException.class,
                () -> new LlamaModel(path, config().devices("CPU").build()))).contains("only takes GPUs"));
        // Not valid as a regular expression
        assertThrows(RuntimeException.class, () -> new LlamaModel(path, config().tensorPlacement(Map.of("(", "CPU")).build()));
        assertThrows(RuntimeException.class, () -> new LlamaModel(path, config().tensorSplit(new float[]{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}).build()));
    }
    
    @Test
    @DisplayName("Placing tensors and threads should not change the output")
    void shouldKeepOutput() {
        String expected = generate(config().devices().build());
        assertFalse(expected.isEmpty());
        for (ModelConfig.Builder builder : List.of(
                config().devices().tensorPlacement(Map.of("ffn_.*", "CPU")),
                config().devices().threadPlacement(ThreadPlacement.onCores(0)).cpuThreads(1).batchThreads(2),
                config().devices().threadPlacement(new ThreadPlacement(Set.of(), true, ThreadPlacement.Priority.NORMAL, 0)).cpuThreads(2))) {
            // The generating thread stays on the chosen cores, so use one that ends
            assertEquals(expected, onNewThread(() -> generate(builder.build())));
        }
    }
    
    private static String onNewThread(Supplier<String> work) {
        return CompletableFuture.supplyAsync(work, command -> new Thread(command).start()).join();
    }
    
    /**
     * Uses the devices of two servers in {@code LLAMA_TEST_RPC_SERVERS}, separated by a comma. llama.cpp's
     * {@code rpc-server} can act as a GPU on a machine without one.
     */
    @Test
    @EnabledIfEnvironmentVariable(named = "LLAMA_TEST_RPC_SERVERS", matches = ".+,.+")
    @DisplayName("Should divide a model between two devices")
    void shouldSplitModel() {
        for (String server : System.getenv("LLAMA_TEST_RPC_SERVERS").split(",")) ComputeDevice.addRemote(server);
        List<ComputeDevice> remote = ComputeDevice.list().stream().filter(device -> device.name().startsWith("RPC")).toList();
        assertEquals(2, remote.size());
        String first = remote.get(0).name(), second = remote.get(1).name();
        String expected = generate(config().gpuLayers(99).devices(first).build());
        
        assertUses(expected, true, true, config().devices(first, second).tensorSplit(1, 1));
        assertUses(expected, true, true, config().devices(second, first).tensorSplit(3, 1).splitMode(SplitMode.LAYER));
        // Flash attention can round differently, and so change the text
        String withFlashAttention = generate(config().gpuLayers(99).devices(first).flashAttention(true).build());
        assertUses(withFlashAttention, true, true, config().devices(first, second).splitMode(SplitMode.TENSOR).flashAttention(true));
        assertUses(expected, false, true, config().devices(first, second).splitMode(SplitMode.NONE).mainGpu(1));
        assertUses(expected, true, false, config().devices(first));
        // RPC cannot divide rows, so this shows that the mode reaches llama.cpp
        assertThrows(RuntimeException.class, () -> generate(config().gpuLayers(99).devices(first, second).splitMode(SplitMode.ROW).build()));
        assertUses(expected, false, false, config().devices(first, second).tensorPlacement(Map.of(".*", "CPU")));
        assertUses(expected, true, false, config().devices(first, second).tensorPlacement(Map.of(".*", first)));
    }
    
    /** Compare the output, and check in llama.cpp's log which of the two devices hold weights */
    private void assertUses(String expected, boolean first, boolean second, ModelConfig.Builder builder) {
        ModelConfig config = builder.gpuLayers(99).build();
        String description = config.getSplitMode() + " " + config.getDevices();
        List<String> remote = ComputeDevice.list().stream().filter(device -> device.name().startsWith("RPC")).map(ComputeDevice::description).toList();
        PrintStream standardError = System.err;
        ByteArrayOutputStream log = new ByteArrayOutputStream();
        System.setErr(new PrintStream(log, true));
        LlamaBindings.enableLogging();
        try (LlamaModel model = new LlamaModel(path, config)) {
            LlamaBindings.disableLogging();
            List<String> buffers = log.toString().lines().filter(line -> line.contains("model buffer size")).toList();
            assertFalse(buffers.isEmpty());
            if (config.getSplitMode() == SplitMode.TENSOR) {
                // Both act as one device
                assertTrue(buffers.stream().anyMatch(line -> line.contains("Meta(")), description + buffers);
            } else {
                assertEquals(first, buffers.stream().anyMatch(line -> line.contains(remote.get(0))), description + buffers);
                assertEquals(second, buffers.stream().anyMatch(line -> line.contains(remote.get(1))), description + buffers);
            }
            assertEquals(expected, generate(model), description);
        } finally {
            LlamaBindings.disableLogging();
            System.setErr(standardError);
        }
    }
}
