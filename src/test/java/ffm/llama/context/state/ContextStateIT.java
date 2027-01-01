package ffm.llama.context.state;

import ffm.llama.IntegrationTestBase;
import ffm.llama.batch.BatchDecoder;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.cache.KvCacheManager;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ContextStateIT extends IntegrationTestBase {
    
    private static LlamaModel sharedModel;
    private LlamaContext context;
    private ContextStateIO stateIO;
    private KvCacheManager kvCache;
    private BatchDecoder decoder;
    private ModelConfig config;
    private int[] promptTokens;
    private long stateSize;
    
    @BeforeAll
    static void loadModel() {
        String resource = System.getenv("LLAMA_TEST_MODEL_RESOURCE");
        assumeTrue(resource != null && !resource.isBlank(),
                () -> "Skipping test: LLAMA_TEST_MODEL_RESOURCE is not set");
        Path modelPath = resourceToPath(resource);
        sharedModel = new LlamaModel(modelPath.toString());
    }
    
    @AfterAll
    static void freeModel() {
        if (sharedModel != null) {
            sharedModel.close();
            sharedModel = null;
        }
    }
    
    @BeforeEach
    void setUp() {
        config = ModelConfig.Builder.create()
                .contextSize(128)
                .batchSize(32)
                .cpuThreads(1)
                .embeddings(false)
                .build();
        context = new LlamaContext(sharedModel, config);
        
        // Create helpers using the context's native pointer
        MemorySegment ctxPtr = context.ptr();
        stateIO = new ContextStateIO(ctxPtr);
        kvCache = new KvCacheManager(ctxPtr, sharedModel);
        decoder  = new BatchDecoder(ctxPtr);
        
        promptTokens = sharedModel.tokenize("Hello llama", true, false);
        assumeTrue(promptTokens.length > 0, "Model must support tokenizing 'Hello llama'");
    }
    
    @AfterEach
    void tearDown() {
        if (context != null) {
            context.close();
            context = null;
        }
    }
    
    private void prefill() {
        LlamaBatch batch = LlamaBatch.create(promptTokens.length);
        for (int i = 0; i < promptTokens.length; i++) {
            batch.add(promptTokens[i], i, 0, i == promptTokens.length - 1);
        }
        assertEquals(0, decoder.decode(batch));
        stateSize = stateIO.getStateSize();
        assumeTrue(stateSize > 0, "State size must be positive after prefill");
    }
    
    @Test
    @DisplayName("Should return positive state size after prefill")
    void shouldHavePositiveStateSize() {
        prefill();
        assertTrue(stateSize > 0);
    }
    
    @Test
    @DisplayName("Should save and load state successfully")
    void shouldSaveAndLoadState() {
        prefill();
        byte[] saved;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buffer = arena.allocate(stateSize);
            long written = stateIO.saveState(buffer, stateSize);
            assertEquals(stateSize, written, "saveState should write exactly stateSize bytes");
            saved = buffer.asSlice(0, stateSize).toArray(ValueLayout.JAVA_BYTE);
        }
        
        kvCache.clearKvCache();
        assertEquals(-1, kvCache.getMaxSequencePosition(0));
        
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buffer = arena.allocateFrom(ValueLayout.JAVA_BYTE, saved);
            long read = stateIO.loadState(buffer, stateSize);
            assertEquals(stateSize, read, "loadState should read exactly stateSize bytes");
        }
        
        assertEquals(promptTokens.length - 1, kvCache.getMaxSequencePosition(0));
    }
    
    @Test
    @DisplayName("Should restore a sequence saved to a file")
    void shouldSaveAndLoadSequenceFile(@TempDir Path dir) {
        prefill();
        String file = dir.resolve("seq.bin").toString();
        assertTrue(stateIO.saveSequenceToFile(file, 0) > 0);
        
        kvCache.clearKvCache();
        assertEquals(-1, kvCache.getMaxSequencePosition(0));
        
        assertTrue(stateIO.loadSequenceFromFile(file, 0) > 0);
        assertEquals(promptTokens.length - 1, kvCache.getMaxSequencePosition(0));
    }
    
    @Test
    @DisplayName("Should restore the tokens saved with a file")
    void shouldSaveTokens(@TempDir Path dir) throws IOException {
        prefill();
        String sequence = dir.resolve("seq.bin").toString(), all = dir.resolve("all.bin").toString();
        stateIO.saveSequenceToFile(sequence, 0, promptTokens);
        stateIO.saveStateToFile(all, promptTokens);
        
        kvCache.clearKvCache();
        assertArrayEquals(promptTokens, stateIO.loadSequenceTokensFromFile(sequence, 0));
        assertEquals(0, kvCache.getMinSequencePosition(0));
        assertEquals(promptTokens.length - 1, kvCache.getMaxSequencePosition(0));
        
        kvCache.clearKvCache();
        assertTrue(stateIO.loadSequenceFromFile(sequence, 0) > 0);
        
        kvCache.clearKvCache();
        assertArrayEquals(promptTokens, stateIO.loadStateFromFile(all));
        assertEquals(promptTokens.length - 1, kvCache.getMaxSequencePosition(0));
        
        // One kind of file is not the other, and a damaged one is refused
        assertThrows(RuntimeException.class, () -> stateIO.loadStateFromFile(sequence));
        assertThrows(RuntimeException.class, () -> stateIO.loadSequenceTokensFromFile(all, 0));
        Path damaged = dir.resolve("damaged.bin");
        byte[] bytes = Files.readAllBytes(Path.of(sequence));
        Files.write(damaged, Arrays.copyOf(bytes, bytes.length / 2));
        assertThrows(RuntimeException.class, () -> stateIO.loadSequenceTokensFromFile(damaged.toString(), 0));
        assertThrows(RuntimeException.class, () -> stateIO.loadSequenceTokensFromFile(dir.resolve("missing").toString(), 0));
    }
    
    @Test
    @DisplayName("Should copy a sequence into another one")
    void shouldCopySequence() {
        try (LlamaContext two = new LlamaContext(sharedModel, ModelConfig.Builder.create().contextSize(256).batchSize(32).maxSequences(2).build())) {
            try (LlamaBatch batch = LlamaBatch.forTokens(promptTokens, 0, 0, true)) {
                assertEquals(0, two.decoder().decode(batch));
            }
            ContextStateIO io = two.contextStateIO();
            for (SequenceStateOption[] options : new SequenceStateOption[][]{{}, {SequenceStateOption.ON_DEVICE}}) {
                two.kvCache().removeKvCacheTokens(1, -1, -1);
                io.loadSequence(io.saveSequence(0, options), 1, options);
                assertEquals(promptTokens.length - 1, two.kvCache().getMaxSequencePosition(1));
            }
            assertThrows(RuntimeException.class, () -> io.loadSequence(new byte[]{1, 2, 3}, 1));
            assertThrows(IllegalArgumentException.class, () -> io.saveSequence(2));
            assertThrows(IllegalArgumentException.class, () -> io.loadSequence(new byte[8], -1));
        }
    }
}
