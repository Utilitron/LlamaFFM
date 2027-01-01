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
    
    private static long count(int[] tokens, int token) {
        return Arrays.stream(tokens).filter(t -> t == token).count();
    }
}
