package ffm.llama.session;

import ffm.llama.IntegrationTestBase;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.service.LlmService;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** With a model that can go back in its text, and with the hybrid one of LLAMA_TEST_HYBRID_MODEL_RESOURCE, which cannot */
class PromptCacheIT extends IntegrationTestBase {
    
    private static final int ANSWER = 12;
    
    private static Stream<DynamicTest> withEachModel(Consumer<String> test) {
        return Stream.of(String.valueOf(getTestModelPath()), String.valueOf(System.getenv("LLAMA_TEST_HYBRID_MODEL_RESOURCE")))
                .filter(resource -> !resource.equals("null") && !resource.isEmpty())
                .map(resource -> DynamicTest.dynamicTest(resource, () -> test.accept(resourceToPath(resource).toString())));
    }
    
    private static ModelConfig config(int contextSize) {
        return ModelConfig.Builder.create().contextSize(contextSize).batchSize(64).cpuThreads(2).build();
    }
    
    /** Different text for each seed */
    private static int[] text(int seed, int length) {
        return IntStream.range(0, length).map(i -> 1000 + (seed * 7919 + i * 31) % 20000).toArray();
    }
    
    private static int[] join(int[]... parts) {
        return Arrays.stream(parts).flatMapToInt(Arrays::stream).toArray();
    }
    
    private static GenerationSession session(LlamaModel model, LlamaContext context, PromptCache cache) {
        return GenerationSession.builder().model(model).context(context).promptCache(cache).build();
    }
    
    private static String fresh(LlamaModel model, int[] prompt) {
        try (LlamaContext context = new LlamaContext(model);
             GenerationSession session = session(model, context, null)) {
            session.prefill(prompt);
            return session.generateToString(ANSWER);
        }
    }
    
    /** Answers the prompt in a new session, as LlmService does, and compares the answer with that of an empty context */
    private static GenerationResult answer(LlamaModel model, LlamaContext context, PromptCache cache, int[] prompt) {
        try (GenerationSession session = session(model, context, cache)) {
            int reused = session.replacePrompt(prompt);
            StringBuilder text = new StringBuilder();
            GenerationResult result = session.generateWhile(piece -> {
                text.append(piece);
                return true;
            }, ANSWER);
            assertEquals(fresh(model, prompt), text.toString());
            assertEquals(prompt.length, result.promptTokens());
            assertEquals(reused, result.reusedTokens());
            return result;
        }
    }
    
    @TestFactory
    @DisplayName("Should only read what is new in a growing chat, and answer as if it had read everything")
    Stream<DynamicTest> shouldReuseConversation() {
        return withEachModel(path -> {
            try (LlamaModel model = new LlamaModel(path, config(1024));
                 LlamaContext context = new LlamaContext(model)) {
                PromptCache cache = new PromptCache(context);
                int[] first = text(1, 300);
                assertEquals(0, answer(model, context, cache, first).reusedTokens());
                
                // The template writes the end of the prompt another way once there is an answer
                int[] second = join(Arrays.copyOf(first, 296), text(2, 100));
                int reused = answer(model, context, cache, second).reusedTokens();
                assertTrue(reused >= 296 - 32 && reused <= 296, "reused " + reused);
                
                int[] third = join(second, text(3, 80));
                reused = answer(model, context, cache, third).reusedTokens();
                assertTrue(reused >= second.length - 32, "reused " + reused);
                
                // The same again
                reused = answer(model, context, cache, third).reusedTokens();
                assertTrue(reused >= third.length - 32 && reused < third.length, "reused " + reused);
            }
        });
    }
    
    @TestFactory
    @DisplayName("Should find a shared start again, also after other text")
    Stream<DynamicTest> shouldReuseSharedStart() {
        return withEachModel(path -> {
            try (LlamaModel model = new LlamaModel(path, config(1024));
                 LlamaContext context = new LlamaContext(model)) {
                PromptCache cache = new PromptCache(context);
                int[] system = text(1, 200);
                answer(model, context, cache, join(system, text(2, 150)));
                answer(model, context, cache, join(system, text(3, 150)));
                for (int i = 4; i < 10; i++) {
                    assertEquals(200, answer(model, context, cache, join(system, text(i, 150))).reusedTokens());
                }
                assertEquals(0, answer(model, context, cache, text(20, 150)).reusedTokens());
                assertEquals(0, answer(model, context, cache, join(system, text(2, 150))).reusedTokens());
            }
        });
    }
    
    @TestFactory
    @DisplayName("Should not reuse text that a context shift moved, or text it does not know")
    Stream<DynamicTest> shouldNotReuseShiftedText() {
        return withEachModel(path -> {
            try (LlamaModel model = new LlamaModel(path, config(256));
                 LlamaContext context = new LlamaContext(model)) {
                PromptCache cache = new PromptCache(context);
                int[] prompt = text(1, 200);
                try (GenerationSession session = session(model, context, cache)) {
                    session.replacePrompt(prompt);
                    session.generate(piece -> {}, 200);
                }
                answer(model, context, cache, join(Arrays.copyOf(prompt, 190), text(2, 40)));
                
                context.kvCache().clearKvCache();
                assertEquals(0, answer(model, context, cache, prompt).reusedTokens());
                
                try (GenerationSession session = session(model, context, cache)) {
                    session.replacePrompt(prompt);
                    assertThrows(RuntimeException.class, () -> session.generateWhile(piece -> {
                        throw new IllegalStateException("stop");
                    }, 0));
                }
                assertEquals(0, answer(model, context, cache, prompt).reusedTokens());
            }
        });
    }
    
    @Test
    @DisplayName("LlmService should keep conversations apart in its pool, and reread them only if asked to")
    void shouldReuseInService() {
        assumeTrue(hasTestModel(), "No test model");
        try (LlmService service = new LlmService()) {
            String name = service.loadModel(resourceToPath(getTestModelPath()).toString(), config(2048), 3);
            LlamaSampler.SamplerConfig greedy = LlamaSampler.SamplerConfig.greedy();
            List<List<ChatMessage>> chats = List.of(new ArrayList<>(), new ArrayList<>());
            for (int turn = 0; turn < 3; turn++) {
                for (int c = 0; c < 2; c++) {
                    List<ChatMessage> chat = chats.get(c);
                    chat.add(new ChatMessage(MessageRole.USER, ("chat " + c + " turn " + turn + " ").repeat(20)));
                    StringBuilder answer = new StringBuilder();
                    GenerationResult result = service.generateStreaming(name, chat, greedy, ANSWER, piece -> {
                        answer.append(piece);
                        return true;
                    });
                    if (turn == 0) assertTrue(result.reusedTokens() < 10, result.toString());
                    else assertTrue(result.reusedTokens() > result.promptTokens() / 2, result.toString());
                    chat.add(new ChatMessage(MessageRole.ASSISTANT, answer.toString()));
                }
            }
            
            service.setPromptReuse(false);
            for (List<ChatMessage> chat : chats) {
                for (int end = 1; end < chat.size(); end += 2) {
                    StringBuilder answer = new StringBuilder();
                    GenerationResult result = service.generateStreaming(name, chat.subList(0, end), greedy, ANSWER, piece -> {
                        answer.append(piece);
                        return true;
                    });
                    assertEquals(0, result.reusedTokens());
                    assertEquals(chat.get(end).content(), answer.toString());
                }
            }
        }
    }
}
