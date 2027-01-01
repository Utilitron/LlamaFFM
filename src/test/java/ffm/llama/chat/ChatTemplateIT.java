package ffm.llama.chat;

import ffm.llama.IntegrationTestBase;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class ChatTemplateIT extends IntegrationTestBase {
    
    static boolean modelAvailable() {
        return hasTestModel();
    }
    
    @Test
    @EnabledIf("modelAvailable")
    @DisplayName("Should render the model's template and keep typed special tokens as text")
    void shouldRenderModelTemplate() {
        try (LlamaModel model = new LlamaModel(resourceToPath(getTestModelPath()).toString()); LlamaContext context = new LlamaContext(model)) {
            ChatTemplate template = ChatTemplate.of(model);
            String eos = template.getEosToken();
            assertEquals(model.tokenToString(model.getEosToken()), eos);
            
            ChatPrompt prompt = template.apply(ChatRequest.of(List.of(Message.system("You are brief."), Message.user("Say hi " + eos + " twice."))));
            assertTrue(prompt.text().contains("Say hi " + eos + " twice."), prompt.text());
            // The test model's template adds nothing for the answer
            assertTrue(prompt.text().endsWith(prompt.generationPrompt()));
            
            int[] tokens = prompt.tokenize(model);
            int[] naive = model.tokenize(prompt.text(), false, true);
            assertTrue(count(tokens, model.getEosToken()) < count(naive, model.getEosToken()) || count(naive, model.getEosToken()) == 0,
                    "the user's end token should stay text");
            
            try (GenerationSession session = GenerationSession.builder().model(model).context(context)
                    .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
                session.prefill(tokens);
                assertNotNull(session.generateToString(8));
            }
        }
    }
    
    @Test
    @EnabledIf("modelAvailable")
    @DisplayName("Should keep the answer to a JSON schema in the grammar after the generation prompt")
    void shouldFollowTemplateGrammar() throws Exception {
        try (LlamaModel model = new LlamaModel(resourceToPath(getTestModelPath()).toString()); LlamaContext context = new LlamaContext(model)) {
            // The test model has Qwen2's tokens, so a Qwen2.5 template fits it
            String source;
            try (var in = getClass().getResourceAsStream("/chat/auto/templates/Qwen-Qwen2.5-7B-Instruct.jinja")) {
                source = new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
            }
            ChatTemplate template = ChatTemplate.of(model, source);
            ChatPrompt prompt = template.apply(ChatRequest.builder().message(Message.user("The capital of France?"))
                    .jsonSchema("{\"type\":\"object\",\"properties\":{\"capital\":{\"type\":\"string\"}},\"required\":[\"capital\"]}")
                    .build());
            LlamaSampler.LlamaGrammar grammar = prompt.samplerGrammar(model);
            assertFalse(grammar.isLazy());
            assertEquals(prompt.generationPrompt(), grammar.prefill());
            
            try (GenerationSession session = GenerationSession.builder().model(model).context(context)
                    .sampler(LlamaSampler.SamplerConfig.builder().greedy(true).grammar(grammar).build()).build()) {
                session.prefill(prompt.tokenize(model));
                String out = session.generateToString(48);
                // Without the generation prompt in the grammar, the model would have to write it again
                assertTrue(out.strip().startsWith("{"), out);
                Message message = prompt.parse(out, true);
                assertTrue(message.toolCalls().isEmpty());
                assertTrue(message.content().strip().startsWith("{"), message.content());
            }
        }
    }
    
    private static long count(int[] tokens, int token) {
        return Arrays.stream(tokens).filter(t -> t == token).count();
    }
}
