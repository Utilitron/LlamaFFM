package ffm.llama.service;

import ffm.llama.IntegrationTestBase;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.message.ToolMessage;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LlmServiceIT extends IntegrationTestBase {
    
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
}
