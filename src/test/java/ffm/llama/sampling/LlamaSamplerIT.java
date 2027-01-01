package ffm.llama.sampling;

import ffm.llama.IntegrationTestBase;
import ffm.llama.batch.BatchDecoder;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler.*;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.condition.EnabledIf;

import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIf("ffm.llama.sampling.LlamaSamplerIT#modelAvailable")
class LlamaSamplerIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    private static LlamaModel model;
    private static LlamaContext context;
    
    @BeforeAll
    static void load() {
        model = new LlamaModel(resourceToPath(getTestModelPath()).toString(),
                ModelConfig.Builder.create().contextSize(512).batchSize(128).build());
        context = new LlamaContext(model);
    }
    
    @AfterAll
    static void close() {
        if (context != null) context.close();
        if (model != null) model.close();
    }
    
    private static int token(String text) {
        int[] tokens = model.tokenize(text, false, false);
        assertEquals(1, tokens.length, "The test needs a single token for " + text);
        return tokens[0];
    }
    
    private static GenerationSession session(SamplerConfig config, String prompt) {
        GenerationSession session = GenerationSession.builder().model(model).context(context).sampler(config).build();
        session.reset();
        session.prefill(model.tokenize(prompt, true, false));
        return session;
    }
    
    private static String generate(SamplerConfig config, String prompt, int tokens) {
        try (GenerationSession session = session(config, prompt)) {
            return session.generateToString(tokens);
        }
    }
    
    private static SamplerConfig.Builder greedy() {
        return SamplerConfig.builder().greedy(true).topK(0).topP(1).minP(0).temperature(1);
    }
    
    /** Makes a token certain unless something forbids or penalizes it */
    private static Map<Integer, Float> prefer(String text) {
        return Map.of(token(text), 500f);
    }
    
    @Test
    @DisplayName("Logit bias should choose and ban tokens")
    void shouldApplyLogitBias() {
        assertEquals("hihi", generate(greedy().logitBias(prefer("hi")).build(), "a", 2));
        assertFalse(generate(greedy().logitBias(Map.of(token("hi"), Float.NEGATIVE_INFINITY)).build(), "a", 5).contains("hi"));
        assertThrows(RuntimeException.class, () -> generate(greedy().logitBias(Map.of(-1, 1f)).build(), "a", 1));
        assertThrows(RuntimeException.class, () -> generate(greedy().grammar(LlamaGrammar.of("root ::= \"a\""))
                .logitBias(Map.of(model.getEosToken(), Float.NEGATIVE_INFINITY)).build(), "a", 1));
    }
    
    @Test
    @DisplayName("Repetition penalties should count the prompt, and forget it on reset")
    void shouldPenalizeTokensFromThePrompt() {
        SamplerConfig config = greedy().logitBias(prefer("hi")).penalties(new Penalties(64, 1, 0, 1000)).build();
        assertNotEquals("hi", generate(config, "hi", 1));
        try (GenerationSession session = session(config, "hi")) {
            session.reset();
            session.prefill(model.tokenize("a", true, false));
            assertEquals("hi", session.generateToString(1));
            assertNotEquals("hi", session.generateToString(1));
        }
    }
    
    @Test
    @DisplayName("DRY should stop a repeated sequence but allow the first tokens")
    void shouldApplyDry() {
        Dry dry = new Dry(1000, 1.75f, 2, 64, List.of("\n"));
        String text = generate(greedy().logitBias(prefer("hi")).dry(dry).build(), "a", 8);
        assertTrue(text.startsWith("hihi"), text);
        assertNotEquals("hi".repeat(8), text);
    }
    
    @Test
    @DisplayName("A grammar with a trigger should leave the text before it alone")
    void shouldStartGrammarAtTrigger() {
        LlamaGrammar grammar = LlamaGrammar.startingAt("root ::= \"hi\" \"yes\"", "hi");
        assertEquals("hiyes", generate(greedy().logitBias(prefer("hi")).grammar(grammar).build(), "a", 10));
        
        LlamaGrammar byToken = new LlamaGrammar("root ::= \"hi\" \"yes\"", "root", List.of(), List.of(token("hi")));
        assertEquals("hiyes", generate(greedy().logitBias(prefer("hi")).grammar(byToken).build(), "a", 10));
        
        // The word is text, not a regular expression, and it does not appear here
        LlamaGrammar unused = LlamaGrammar.startingAt("root ::= \"yes\"", "(.*[");
        assertEquals("hihi", generate(greedy().logitBias(prefer("hi")).grammar(unused).build(), "a", 2));
    }
    
    @Test
    @DisplayName("XTC should remove the most likely token when another is likely enough")
    void shouldApplyXtc() {
        // The high temperature brings the two within reach of each other, far above every other token
        SamplerConfig.Builder two = greedy().temperature(100).logitBias(Map.of(token("hi"), 5020f, token("yes"), 5000f));
        assertEquals("hi", generate(two.build(), "a", 1));
        assertEquals("yes", generate(two.xtc(new Xtc(1, 0.1f)).build(), "a", 1));
    }
    
    @Test
    @DisplayName("Every other sampler should generate, and repeat itself with the same seed")
    void shouldGenerateWithEachSampler() {
        List<SamplerConfig.Builder> configs = List.of(
                SamplerConfig.builder().typicalP(0.5f),
                SamplerConfig.builder().topNSigma(2),
                SamplerConfig.builder().dynamicTemperature(new DynamicTemperature(0.5f, 1)),
                SamplerConfig.builder().mirostat(new Mirostat(1, 5, 0.1f)),
                SamplerConfig.builder().mirostat(Mirostat.v2()),
                SamplerConfig.builder().adaptiveP(new AdaptiveP(0.3f, 0.9f)),
                SamplerConfig.builder().infill(true),
                SamplerConfig.builder().penalties(Penalties.repeat(1.1f)).dry(Dry.of(0.8f)).xtc(new Xtc(0.5f, 0.1f)));
        for (SamplerConfig.Builder builder : configs) {
            SamplerConfig config = builder.seed(7).build();
            assertEquals(generate(config, "hello", 20), generate(config, "hello", 20));
        }
    }
    
    @Test
    @DisplayName("Should explain that a sampler needs the vocabulary")
    void shouldRequireVocabulary() {
        RuntimeException error = assertThrows(RuntimeException.class,
                () -> new LlamaSampler(greedy().penalties(Penalties.repeat(1.1f)).build(), null));
        assertTrue(error.getCause().getMessage().contains("vocabulary"), error.toString());
    }
    
    @Test
    @DisplayName("Should sample the same greedy text on the GPU")
    void shouldSampleOnGpu() {
        String prompt = "The quick brown fox";
        SamplerConfig.Builder penalized = greedy().penalties(Penalties.repeat(1.3f));
        assertEquals(generate(greedy().build(), prompt, 20), generate(greedy().gpuSampling(true).build(), prompt, 20));
        assertEquals(generate(penalized.build(), prompt, 20), generate(penalized.gpuSampling(true).build(), prompt, 20));
        
        // Of these, some or all run on the CPU
        SamplerConfig.Builder random = SamplerConfig.builder().gpuSampling(true);
        for (SamplerConfig config : List.of(random.build(), random.typicalP(0.9f).build(), random.mirostat(Mirostat.v2()).build(),
                greedy().gpuSampling(true).grammar(LlamaGrammar.of("root ::= [a-z ]+")).build())) {
            generate(config, prompt, 5);
        }
        
        // And the context samples on the CPU again
        assertEquals(generate(greedy().build(), prompt, 20), generate(greedy().build(), prompt, 20));
    }
    
    @Test
    @DisplayName("Should return the candidates left by the GPU")
    void shouldReturnCandidates() {
        int[] prompt = model.tokenize("The quick brown fox", true, false);
        SamplerConfig config = SamplerConfig.builder().topK(5).topP(1).minP(0).temperature(1).gpuSampling(true).build();
        try (LlamaSampler sampler = new LlamaSampler(config, model.vocabPtr());
             LlamaBatch batch = LlamaBatch.forTokens(prompt, 0, 0, true)) {
            context.kvCache().clearKvCache();
            assertTrue(context.setSampler(0, sampler));
            assertThrows(IllegalStateException.class, () -> context.setSampler(0, sampler));
            assertEquals(0, context.decoder().decode(batch));
            
            BatchDecoder.Sampled sampled = context.decoder().getSampled(-1);
            assertEquals(5, sampled.candidates().length);
            assertEquals(5, sampled.logits().length);
            assertEquals(5, sampled.probabilities().length);
            assertTrue(IntStream.of(sampled.candidates()).anyMatch(token -> token == sampled.token()));
            assertEquals(sampled.token(), sampler.sample(context, -1));
        }
        assertEquals(-1, decodeWithoutSampler(prompt).token());
    }
    
    private static BatchDecoder.Sampled decodeWithoutSampler(int[] prompt) {
        context.kvCache().clearKvCache();
        try (LlamaBatch batch = LlamaBatch.forTokens(prompt, 0, 0, true)) {
            assertEquals(0, context.decoder().decode(batch));
        }
        return context.decoder().getSampled(-1);
    }
    
    private static final String SCHEMA = """
            {"type": "object", "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer", "minimum": 1, "maximum": 99},
             "color": {"enum": ["red", "green"]}}, "required": ["ok", "n", "color"], "additionalProperties": false}""";
    
    @Test
    @DisplayName("Should only write JSON that matches a JSON schema")
    void shouldFollowJsonSchema() {
        assertMatchesSchema(generate(greedy().grammar(LlamaGrammar.fromJsonSchema(SCHEMA)).build(), "Answer in JSON:", 60));
        
        // The schema of the model's configuration, for samplers without a grammar
        try (LlamaModel schemaModel = new LlamaModel(resourceToPath(getTestModelPath()).toString(),
                ModelConfig.Builder.create().contextSize(512).batchSize(128).jsonSchema(SCHEMA).build());
             LlamaContext schemaContext = new LlamaContext(schemaModel);
             GenerationSession session = GenerationSession.builder().model(schemaModel).context(schemaContext).sampler(greedy().build()).build()) {
            session.prefill(schemaModel.tokenize("Answer in JSON:", true, false));
            assertMatchesSchema(session.generateToString(60));
        }
    }
    
    @SuppressWarnings("unchecked")
    private static void assertMatchesSchema(String text) {
        Map<String, Object> json = (Map<String, Object>) ffm.llama.json.Json.parse(text);
        assertEquals(List.of("ok", "n", "color"), List.copyOf(json.keySet()), text);
        assertInstanceOf(Boolean.class, json.get("ok"));
        long n = (Long) json.get("n");
        assertTrue(n >= 1 && n <= 99, text);
        assertTrue(List.of("red", "green").contains(json.get("color")), text);
    }
}
