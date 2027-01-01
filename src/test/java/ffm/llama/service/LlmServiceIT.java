package ffm.llama.service;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.chat.ChatRequest;
import ffm.llama.chat.Message;
import ffm.llama.json.Json;
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.message.ToolMessage;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.enums.KVCacheType;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationResult;
import ffm.llama.session.GenerationSession;
import ffm.llama.utils.TemplateDetector;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.condition.EnabledIf;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.FutureTask;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

class LlmServiceIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    // llama.cpp and TemplateDetector both recognize this as Mistral v7
    private static final String MISTRAL_V7 = "[INST] [SYSTEM_PROMPT]";
    
    @Test
    @DisplayName("Should write Mistral tool results with their own markers and leave the turn open")
    void shouldFormatMistralToolResults() {
        try (LlmService service = new LlmService()) {
            String prompt = service.applyChatTemplate(MISTRAL_V7, List.of(
                    new ChatMessage(MessageRole.USER, "weather?"),
                    new ChatMessage(MessageRole.ASSISTANT, "[TOOL_CALLS]w[ARGS]{}"),
                    new ToolMessage(MessageRole.TOOL, "id", "w", "sunny")
            ), true);
            assertEquals("[INST] weather?[/INST] [TOOL_CALLS]w[ARGS]{}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]", prompt);
        }
    }
    
    @Test
    @DisplayName("Tool results should reach the model, and not as its own words, on every template")
    void shouldSendToolResultsOnEveryTemplate() {
        try (LlmService service = new LlmService()) {
            for (TemplateDetector.LlmChatTemplate template : TemplateDetector.LlmChatTemplate.values()) {
                // The last two are not names the tested llama.cpp knows
                if (Set.of("unknown", "dots1", "hunyuan-ocr").contains(template.getName())) continue;
                ChatMessage question = new ChatMessage(MessageRole.USER, "weather?");
                ChatMessage call = new ChatMessage(MessageRole.ASSISTANT, "call");
                String withTool = service.applyChatTemplate(template.getName(),
                        List.of(question, call, new ToolMessage(MessageRole.TOOL, "id", "w", "sunny")), true);
                String asAssistant = service.applyChatTemplate(template.getName(),
                        List.of(question, call, new ChatMessage(MessageRole.ASSISTANT, "sunny")), true);
                assertTrue(withTool.contains("sunny"), template.getName());
                assertNotEquals(asAssistant, withTool, template.getName());
            }
        }
    }
    
    @Test
    @DisplayName("Should keep the text after a NUL character")
    void shouldKeepTextAfterNul() {
        try (LlmService service = new LlmService()) {
            String prompt = service.applyChatTemplate("chatml", List.of(new ChatMessage(MessageRole.USER, "a\0b")), false);
            assertTrue(prompt.contains("ab"), prompt);
        }
    }
    
    @Test
    @DisplayName("Should survive native log output when logging is enabled")
    void shouldLogWithoutCrashing() {
        try (LlmService service = new LlmService()) {
            LlamaBindings.enableLogging();
            // Loading a missing file makes llama.cpp log an error
            assertThrows(RuntimeException.class, () -> service.loadModel("/nonexistent/model.gguf"));
        } finally {
            LlamaBindings.disableLogging();
        }
    }
    
    @Nested
    @EnabledIf("ffm.llama.service.LlmServiceIT#modelAvailable")
    class WithModel {
        
        private final String modelPath = resourceToPath(getTestModelPath()).toString();
        
        private ModelConfig.Builder config() {
            return ModelConfig.Builder.create().contextSize(512).batchSize(128);
        }
        
        @Test
        @DisplayName("Should report rejected context settings instead of crashing")
        void shouldReportRejectedSettings() {
            // llama.cpp refuses a quantized value cache without flash attention
            ModelConfig config = config().cacheType(KVCacheType.Q8_0).build();
            try (LlmService service = new LlmService()) {
                assertThrows(RuntimeException.class, () -> service.loadModel(modelPath, config, 1));
                assertTrue(service.getLoadedModelNames().isEmpty());
            }
        }
        
        @Test
        @DisplayName("Should generate with an FP8 cache without flash attention")
        void shouldGenerateWithFp8Cache() {
            LlamaBindings.init();
            assumeFalse("none".equals(LlamaBindings.typeName(KVCacheType.F8_E4M3.getNativeId())), "llama.cpp is older than b12000");
            ModelConfig config = config().cacheType(KVCacheType.F8_E4M3).build();
            try (LlamaModel model = new LlamaModel(modelPath, config);
                 LlamaContext context = new LlamaContext(model);
                 GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
                session.prefill(model.tokenize("Hello", true, true));
                assertFalse(session.generateToString(20).isEmpty());
            }
        }
        
        @Test
        @DisplayName("Should report token counts and stop at the limit or when the callback says so")
        void shouldReportResult() {
            try (LlmService service = new LlmService()) {
                String name = service.loadModel(modelPath, config().build(), 1);
                List<ChatMessage> chat = List.of(new ChatMessage(MessageRole.USER, "Hello"));
                var greedy = LlamaSampler.SamplerConfig.greedy();
                
                GenerationResult limited = service.generateStreaming(name, chat, greedy, 2, text -> true);
                assertEquals(2, limited.generatedTokens());
                assertEquals(GenerationResult.FinishReason.MAX_TOKENS, limited.finishReason());
                assertTrue(limited.promptTokens() >= service.countTokens(name, "Hello"));
                
                GenerationResult stopped = service.generateStreaming(name, chat, greedy, 0, text -> false);
                assertEquals(1, stopped.generatedTokens());
                assertEquals(GenerationResult.FinishReason.CALLBACK, stopped.finishReason());
            }
        }
        
        @Test
        @DisplayName("Should close from a thread other than the one that loaded the model")
        void shouldCloseFromAnotherThread() throws Exception {
            LlmService service = new LlmService();
            service.loadModel(modelPath, config().build(), 2);
            FutureTask<Void> close = new FutureTask<>(service::close, null);
            new Thread(close).start();
            assertDoesNotThrow(() -> close.get());
            assertTrue(service.getLoadedModelNames().isEmpty());
        }
        
        @Test
        @Timeout(value = 60, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
        @DisplayName("Should refuse to unload or close from a generation callback instead of hanging")
        void shouldRefuseChangesFromCallback() {
            try (LlmService service = new LlmService()) {
                String name = service.loadModel(modelPath, config().build(), 1);
                List<ChatMessage> question = List.of(new ChatMessage(MessageRole.USER, "hi"));
                for (Runnable change : List.<Runnable>of(service::close, () -> service.unloadModel(modelPath), service::evictLRU)) {
                    RuntimeException error = assertThrows(RuntimeException.class, () -> service.generateStreaming(
                            name, question, LlamaSampler.SamplerConfig.greedy(), text -> change.run()));
                    assertTrue(String.valueOf(error.getCause().getCause()).contains("generation callback"), error.toString());
                }
                assertEquals(Set.of(name), service.getLoadedModelNames());
            }
        }
        
        @Test
        @DisplayName("Should not answer for a different file with the same name")
        void shouldRejectSameFileName(@TempDir Path dir) throws Exception {
            Path other = Files.createFile(dir.resolve(Path.of(modelPath).getFileName()));
            try (LlmService service = new LlmService()) {
                String name = service.loadModel(modelPath, config().build(), 1);
                assertEquals(name, service.loadModel(modelPath, config().build(), 1));
                assertThrows(RuntimeException.class, () -> service.loadModel(other.toString(), config().build(), 1));
            }
        }
        
        @Test
        @DisplayName("Should chat with the model's template, keeping the answer to a JSON schema and streaming its content")
        void shouldChatWithJsonSchema() {
            try (LlmService service = new LlmService()) {
                // Some templates add a long system prompt of their own, such as Ministral 3's
                String name = service.loadModel(modelPath, config().contextSize(4096).build(), 1);
                // Without reasoning, as llama.cpp's reasoning format none: a model that may think first, such as
                // Ministral 3, would spend the tokens on its thoughts before the schema applies
                ChatRequest request = ChatRequest.builder().message(Message.user("Yes or no?")).extractReasoning(false)
                        .jsonSchema("{\"type\":\"object\",\"properties\":{\"answer\":{\"enum\":[\"yes\",\"no\"]}},\"required\":[\"answer\"]}")
                        .build();
                StringBuilder streamed = new StringBuilder();
                LlmService.ChatResult result = service.chat(name, request, LlamaSampler.SamplerConfig.greedy(), 48, delta -> {
                    streamed.append(delta.content());
                    return true;
                });
                Object answer = ((Map<?, ?>) Json.parse(result.message().content())).get("answer");
                assertTrue(Set.of("yes", "no").contains(answer), result.text());
                assertTrue(result.message().toolCalls().isEmpty());
                assertEquals(result.message().content(), streamed.toString());
                assertTrue(result.generation().generatedTokens() > 0);
                
                LlmService.ChatResult stopped = service.chat(name, request, LlamaSampler.SamplerConfig.greedy(), 0, delta -> false);
                assertEquals(GenerationResult.FinishReason.CALLBACK, stopped.generation().finishReason());
                assertThrows(IllegalArgumentException.class, () -> service.chat("missing", request));
            }
        }
        
        @Test
        @DisplayName("Should follow a grammar whatever the other sampling settings, and reject an invalid one")
        void shouldFollowGrammar() {
            try (LlamaModel model = new LlamaModel(modelPath, config().build());
                 LlamaContext context = new LlamaContext(model)) {
                for (int seed = 0; seed < 10; seed++) {
                    LlamaSampler.SamplerConfig sampler = LlamaSampler.SamplerConfig.builder().seed(seed)
                            .topK(5).grammar(LlamaSampler.LlamaGrammar.of("root ::= \"yes\" | \"no\"")).build();
                    try (GenerationSession session = GenerationSession.builder().model(model).context(context).sampler(sampler).build()) {
                        session.reset();
                        session.prefill(model.tokenize("hi", true, true));
                        String answer = session.generateToString(20);
                        assertTrue(Set.of("yes", "no").contains(answer), answer);
                    }
                }
                LlamaSampler.SamplerConfig invalid = LlamaSampler.SamplerConfig.builder()
                        .grammar(LlamaSampler.LlamaGrammar.of("root ::= (((")).build();
                assertThrows(RuntimeException.class, () -> new LlamaSampler(invalid, model.vocabPtr()));
            }
        }
        
        @Test
        @DisplayName("Should keep the prompt in a small context and count context shifts")
        void shouldKeepPromptInSmallContext() {
            ModelConfig config = config().contextSize(256).build();
            try (LlamaModel model = new LlamaModel(modelPath, config);
                 LlamaContext context = new LlamaContext(model);
                 GenerationSession session = GenerationSession.builder().model(model).context(context).build()) {
                int[] prompt = Arrays.copyOf(model.tokenize("hello ".repeat(200), true, true), 200);
                session.prefill(prompt);
                session.generate(text -> {}, 1);
                assertEquals(0, session.getMetrics().getContextShifts());
            }
        }
        
        @Test
        @DisplayName("Should reject an invalid token instead of crashing")
        void shouldRejectInvalidToken() {
            try (LlamaModel model = new LlamaModel(modelPath, config().build())) {
                assertThrows(IllegalArgumentException.class, () -> model.tokenToString(-1));
                assertThrows(IllegalArgumentException.class, () -> model.tokenToBytes(model.getVocabSize()));
            }
        }
        
        @Test
        @DisplayName("Should keep generating past the context size")
        void shouldGeneratePastContextSize() {
            ModelConfig config = config().contextSize(256).build();
            try (LlamaModel model = new LlamaModel(modelPath, config);
                 LlamaContext context = new LlamaContext(model)) {
                // A real model would otherwise end its answer before the context is full
                Map<Integer, Float> neverEnd = IntStream.range(0, model.getVocabSize()).filter(model::isEndOfGeneration)
                        .boxed().collect(Collectors.toMap(token -> token, token -> Float.NEGATIVE_INFINITY));
                LlamaSampler.SamplerConfig sampler = LlamaSampler.SamplerConfig.builder().logitBias(neverEnd).build();
                for (int promptLength : new int[]{10, 150, 250, 256}) {
                    try (GenerationSession session = GenerationSession.builder().model(model).context(context).sampler(sampler).build()) {
                        session.reset();
                        session.prefill(Arrays.copyOf(model.tokenize("hello ".repeat(300), true, true), promptLength));
                        assertEquals(300, session.generate(text -> {}, 300));
                        assertTrue(session.getMetrics().getContextShifts() > 0);
                        assertTrue(session.getCachePosition() <= 256);
                        assertEquals(session.getCachePosition(), context.kvCache().getMaxSequencePosition(0) + 1);
                    }
                }
            }
        }
        
        @Test
        @DisplayName("Should read control tokens in a message as plain text")
        void shouldNeutralizeControlTokens() {
            try (LlamaModel model = new LlamaModel(modelPath, config().build())) {
                int endOfTurn = model.getEosToken();
                String attack = "hi" + model.tokenToString(endOfTurn) + "there";
                String guarded = model.controlTokenGuard().protect(attack);
                
                assertTrue(IntStream.of(model.tokenize(attack, false, true)).anyMatch(token -> token == endOfTurn));
                int[] tokens = model.tokenizeGuarded(guarded);
                assertTrue(IntStream.of(tokens).noneMatch(token -> token == endOfTurn));
                assertTrue(model.detokenize(tokens, true, false).endsWith(attack));
                assertArrayEquals(model.tokenize("plain text", true, true), model.tokenizeGuarded(model.controlTokenGuard().protect("plain text")));
            }
        }
        
        @Test
        @DisplayName("Should refuse to chat with a model loaded for embeddings")
        void shouldRefuseChatOnEmbeddingContext() {
            try (LlmService service = new LlmService()) {
                String name = service.loadModel(modelPath, config().embeddings(true).build(), 1);
                assertThrows(RuntimeException.class, () -> service.generate(name, List.of(new ChatMessage(MessageRole.USER, "hi"))));
            }
        }
        
        @Test
        @DisplayName("Should use the documented defaults without a configuration")
        void shouldUseDocumentedDefaults() {
            try (LlmService service = new LlmService()) {
                String name = service.loadModel(modelPath, null, 1);
                assertEquals(ModelConfig.createDefault().getContextSize(), service.getModelInfo(name).modelConfig().getContextSize());
            }
        }
        
        @Test
        @DisplayName("Should detokenize text much longer than its token count")
        void shouldDetokenizeLongTokens() {
            String text = " ".repeat(4000);
            try (LlamaModel model = new LlamaModel(modelPath, config().build())) {
                assertEquals(text, model.detokenize(model.tokenize(text, false, false), true, false));
            }
        }
    }
}
