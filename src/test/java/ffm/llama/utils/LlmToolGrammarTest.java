package ffm.llama.utils;

import ffm.llama.message.ChatMessage;
import ffm.llama.message.LlmMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.message.ToolMessage;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LlmToolGrammarTest {
    
    private static final LlmMessage USER = new ChatMessage(MessageRole.USER, "weather?");
    private static final LlmMessage CALL = new ChatMessage(MessageRole.ASSISTANT, "[TOOL_CALLS]w[ARGS]{}");
    private static final LlmMessage ANSWER = new ChatMessage(MessageRole.ASSISTANT, "Sunny");
    
    private static LlmMessage result(String content) {
        return new ToolMessage(MessageRole.TOOL, "id", "w", content);
    }
    
    @Test
    @DisplayName("Should fold results and the answer into the assistant turn that called the tools")
    void shouldFoldWholeExchange() {
        assertEquals(List.of(USER,
                        new ChatMessage(MessageRole.ASSISTANT,
                                "[TOOL_CALLS]w[ARGS]{}</s>[TOOL_RESULTS]a[/TOOL_RESULTS][TOOL_RESULTS]b[/TOOL_RESULTS]Sunny"),
                        USER),
                LlmToolGrammar.foldToolResults(List.of(USER, CALL, result("a"), result("b"), ANSWER, USER)));
    }
    
    @Test
    @DisplayName("Should ask Llama for its own call format")
    void shouldUseLlamaFormat() {
        String prompt = LlmToolGrammar.injectTools(TemplateDetector.LlmChatTemplate.LLAMA_3, "[]");
        assertTrue(prompt.contains("{\"name\": function name, \"parameters\":"));
        assertFalse(prompt.contains("\"arguments\""));
    }
    
    @Test
    @DisplayName("Should use a role the model knows for tool results")
    void shouldUseKnownRoleForResults() {
        assertTrue(LlmToolGrammar.needsToolResultsFromUser(TemplateDetector.LlmChatTemplate.GEMMA));
        assertEquals("ipython", LlmToolGrammar.roleName(TemplateDetector.LlmChatTemplate.LLAMA_3, MessageRole.TOOL));
        assertEquals("tool", LlmToolGrammar.roleName(TemplateDetector.LlmChatTemplate.GRANITE_4_0, MessageRole.TOOL));
        assertEquals("user", LlmToolGrammar.roleName(TemplateDetector.LlmChatTemplate.LLAMA_3, MessageRole.USER));
    }
    
    @Test
    @DisplayName("Should remove thinking from earlier turns only")
    void shouldRemoveOldThinking() {
        LlmMessage thought = new ChatMessage(MessageRole.ASSISTANT, "<think>\nhm\n</think>\n\nSunny");
        assertEquals(List.of(USER, ANSWER, USER, thought),
                LlmToolGrammar.withoutOldThinking(List.of(USER, thought, USER, thought)));
        List<LlmMessage> toolRound = LlmToolGrammar.toolResultsFromUser(TemplateDetector.LlmChatTemplate.CHATML, List.of(USER, thought, result("a")));
        assertEquals(toolRound, LlmToolGrammar.withoutOldThinking(toolRound));
    }
    
    @Test
    @DisplayName("Should name the tool in results for Gemma")
    void shouldNameToolForGemma() {
        assertEquals("<tool_response>\n{\"name\": \"w\", \"content\": \"a \\\"b\\\"\\n\"}\n</tool_response>",
                LlmToolGrammar.toolResultsFromUser(TemplateDetector.LlmChatTemplate.GEMMA, List.of(result("a \"b\"\n"))).getFirst().content());
    }
    
    @Test
    @DisplayName("Should keep each round of tool calls in order")
    void shouldFoldSeveralRounds() {
        assertEquals(List.of(new ChatMessage(MessageRole.ASSISTANT,
                        "[TOOL_CALLS]w[ARGS]{}</s>[TOOL_RESULTS]a[/TOOL_RESULTS][TOOL_CALLS]w[ARGS]{}</s>[TOOL_RESULTS]b[/TOOL_RESULTS]")),
                LlmToolGrammar.foldToolResults(List.of(CALL, result("a"), CALL, result("b"))));
    }
    
    @Test
    @DisplayName("Should leave conversations without tools unchanged")
    void shouldLeaveOthersUnchanged() {
        assertEquals(List.of(USER, ANSWER, USER), LlmToolGrammar.foldToolResults(List.of(USER, ANSWER, USER)));
    }
    
    @Test
    @DisplayName("Should send each run of results as one user message")
    void shouldSendResultsFromUser() {
        assertEquals(List.of(USER, CALL,
                        new ChatMessage(MessageRole.USER, "<tool_response>\na\n</tool_response>\n<tool_response>\nb\n</tool_response>"),
                        ANSWER),
                LlmToolGrammar.toolResultsFromUser(TemplateDetector.LlmChatTemplate.CHATML, List.of(USER, CALL, result("a"), result("b"), ANSWER)));
    }
}
