package ffm.llama.batch;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.BatchBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import ffm.llama.session.GenerationResult;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class BatchDecoderIT extends IntegrationTestBase {
    
    private static LlamaModel sharedModel;
    private LlamaContext context;
    private int[] tokens;
    
    @BeforeAll
    static void loadModel() {
        sharedModel = new LlamaModel(resourceToPath(getTestModelPath()).toString());
    }
    
    @AfterAll
    static void closeModel() {
        if (sharedModel != null) sharedModel.close();
    }
    
    @BeforeEach
    void setUp() {
        context = new LlamaContext(sharedModel, ModelConfig.Builder.create().contextSize(256).batchSize(32).maxSequences(2).build());
        tokens = sharedModel.tokenize("The quick brown fox", true, false);
    }
    
    @AfterEach
    void tearDown() {
        context.close();
    }
    
    private float[] logits() {
        return context.decoder().getLogitsIth(-1).reinterpret(4L * sharedModel.getVocabSize()).toArray(ValueLayout.JAVA_FLOAT);
    }
    
    private float[] decodePrompt(int seqId) {
        try (LlamaBatch batch = LlamaBatch.forTokens(tokens, 0, seqId, true)) {
            assertEquals(0, context.decoder().decode(batch));
        }
        return logits();
    }
    
    @Test
    @DisplayName("Should put a token in several sequences")
    void shouldShareTokens() {
        try (LlamaContext shared = new LlamaContext(sharedModel,
                     ModelConfig.Builder.create().contextSize(256).batchSize(32).maxSequences(2).unifiedKvCache(true).build());
             LlamaBatch batch = new LlamaBatch(tokens.length, 2)) {
            for (int i = 0; i < tokens.length; i++) batch.add(tokens[i], i, new int[]{0, 1}, i == tokens.length - 1);
            assertThrows(IllegalStateException.class, () -> batch.add(tokens[0], 0, 0, false));
            assertEquals(0, shared.decoder().decode(batch));
            assertEquals(tokens.length - 1, shared.kvCache().getMaxSequencePosition(0));
            assertEquals(tokens.length - 1, shared.kvCache().getMaxSequencePosition(1));
        }
    }
    
    @Test
    @DisplayName("Should refuse batches that llama.cpp cannot run")
    void shouldRefuseInvalidBatches() {
        int[] tooMany = new int[33];
        try (LlamaBatch large = LlamaBatch.forTokens(tooMany, 0, 0, true);
             LlamaBatch unknownSequence = LlamaBatch.forSingleToken(tokens[0], 0, 2);
             LlamaBatch unknownToken = LlamaBatch.forSingleToken(sharedModel.getVocabSize(), 0, 0);
             LlamaBatch single = LlamaBatch.create(1)) {
            assertThrows(IllegalArgumentException.class, () -> context.decoder().decode(large));
            assertTrue(context.decoder().decode(unknownSequence) < 0);
            assertTrue(context.decoder().decode(unknownToken) < 0);
            assertThrows(IllegalArgumentException.class, () -> single.add(tokens[0], 0, new int[]{0, 1}, true));
        }
        // And still work afterwards
        decodePrompt(0);
    }
    
    @Test
    @DisplayName("Should take embeddings in place of tokens")
    void shouldTakeEmbeddings() {
        int size = sharedModel.getArchitecture().inputEmbeddingSize();
        try (LlamaBatch batch = LlamaBatch.create(2); LlamaBatch wrong = LlamaBatch.create(1)) {
            batch.addEmbedding(new float[size], new int[]{0}, 0, false);
            batch.addEmbedding(new float[size], new int[]{1}, 0, true);
            wrong.addEmbedding(new float[size + 1], new int[]{0}, 0, true);
            if (!BatchBindings.EXTENDED) {
                assertThrows(UnsupportedOperationException.class, () -> context.decoder().decode(batch));
                return;
            }
            assertTrue(context.decoder().decode(wrong) < 0);
            assertEquals(0, context.decoder().decode(batch));
            assertEquals(1, context.kvCache().getMaxSequencePosition(0));
        }
    }
    
    @Test
    @DisplayName("Should stop a decode")
    void shouldAbort() {
        float[] expected = decodePrompt(0);
        context.kvCache().clearKvCache();
        
        AtomicInteger calls = new AtomicInteger();
        context.setAbortCheck(() -> calls.incrementAndGet() > 0);
        try (LlamaBatch batch = LlamaBatch.forTokens(tokens, 0, 0, true)) {
            assertEquals(2, context.decoder().decode(batch));
        }
        assertTrue(calls.get() > 0);
        
        context.setAbortCheck(() -> {throw new IllegalStateException("must not end the JVM");});
        try (LlamaBatch batch = LlamaBatch.forTokens(tokens, 0, 0, true)) {
            assertEquals(2, context.decoder().decode(batch));
        }
        
        context.setAbortCheck(null);
        context.kvCache().clearKvCache();
        assertArrayEquals(expected, decodePrompt(0));
    }
    
    @Test
    @DisplayName("Should end a generation when the check stops it")
    void shouldAbortGeneration() {
        try (GenerationSession session = GenerationSession.builder().model(sharedModel).context(context)
                .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
            session.prefill(tokens);
            context.setAbortCheck(() -> true);
            GenerationResult result = session.generateWhile(text -> true, 5);
            // A random model can also end its reply at once
            assumeTrue(result.finishReason() != GenerationResult.FinishReason.END_OF_GENERATION);
            assertEquals(GenerationResult.FinishReason.CALLBACK, result.finishReason());
            assertEquals(1, result.generatedTokens());
            assertThrows(IllegalStateException.class, () -> session.generateWhile(text -> true, 5));
        }
    }
    
    @Test
    @DisplayName("Should change threads and attention")
    void shouldChangeContext() {
        float[] expected = decodePrompt(0);
        context.setThreads(1, 1);
        context.synchronize();
        context.setCausalAttention(false);
        context.setCausalAttention(true);
        context.setEmbeddings(true);
        context.setEmbeddings(false);
        context.kvCache().clearKvCache();
        assertArrayEquals(expected, decodePrompt(0), 0.01f);
        assertThrows(IllegalArgumentException.class, () -> context.setThreads(0, 1));
    }
    
    @Test
    @DisplayName("Should generate with an encoder model")
    @EnabledIfEnvironmentVariable(named = "LLAMA_TEST_ENCODER_MODEL", matches = ".+")
    void shouldTranslate() {
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(System.getenv("LLAMA_TEST_ENCODER_MODEL"),
                    ModelConfig.Builder.create().contextSize(512).batchSize(512).build(), 1);
            for (int i = 0; i < 2; i++) {
                String german = service.generate(name, List.of(new ChatMessage(MessageRole.USER, "translate English to German: The house is wonderful.")));
                assertTrue(german.contains("Haus"), german);
            }
        }
    }
}
