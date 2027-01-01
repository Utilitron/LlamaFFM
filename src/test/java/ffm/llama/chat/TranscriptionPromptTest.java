package ffm.llama.chat;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** The same prompts as llama.cpp's common_chat_get_asr_prompt */
class TranscriptionPromptTest {
    
    @Test
    @DisplayName("Should ask a model without a preset to transcribe in the user message")
    void shouldUseDefault() {
        TranscriptionPrompt p = TranscriptionPrompt.of("{{ messages }}", "en", 0, "");
        assertEquals("", p.system());
        assertEquals("Transcribe audio to text", p.user());
        assertFalse(p.hasLanguage());
        assertEquals(TranscriptionPrompt.of((String) null, null, 0, null), p);
    }
    
    @Test
    @DisplayName("Should give LFM2 and LFM3-Audio their system prompts, LFM3 with the language's name")
    void shouldUseLfm() {
        TranscriptionPrompt lfm2 = TranscriptionPrompt.of("<|tool_list_start|>x<|tool_list_end|>", "de", 0, "");
        assertEquals("Perform ASR.", lfm2.system());
        assertEquals("", lfm2.user());
        assertFalse(lfm2.hasLanguage());
        
        String lfm3 = "<additional_tools>";
        assertEquals("Perform ASR.", TranscriptionPrompt.of(lfm3, "", 0, "").system());
        assertEquals("Perform ASR in German.", TranscriptionPrompt.of(lfm3, "DE", 0, "").system());
        assertEquals("Perform ASR in xx.", TranscriptionPrompt.of(lfm3, "xx", 0, "").system());
        assertTrue(TranscriptionPrompt.of(lfm3, "", 0, "").hasLanguage());
    }
    
    @Test
    @DisplayName("Should give VibeVoice ASR the audio's length, with the context if there is one")
    void shouldUseVibeVoice() {
        String src = "You are a helpful assistant that transcribes audio input into text output in JSON format.";
        TranscriptionPrompt p = TranscriptionPrompt.of(src, "", 12.5, "");
        assertEquals("\nThis is a 12.50 seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content", p.user());
        assertTrue(p.mediaFirst());
        assertTrue(p.needsAudioLength());
        assertFalse(p.hasContext());
        TranscriptionPrompt withContext = TranscriptionPrompt.of(src, "", 3, "Alice, Bob");
        assertEquals("\nThis is a 3.00 seconds audio, with extra info: Alice, Bob\n\nPlease transcribe it with these keys: Start time, End time, Speaker ID, Content",
                withContext.user());
        assertTrue(withContext.hasContext());
    }
    
    @Test
    @DisplayName("Should start Qwen3-ASR's answer with a language it knows, by code or name")
    void shouldUseQwen3Asr() {
        String src = "<asr_text>";
        assertEquals("language English<asr_text>", TranscriptionPrompt.of(src, "en-US", 0, "").assistantPrefix());
        assertEquals("language Cantonese<asr_text>", TranscriptionPrompt.of(src, "cantonese", 0, "").assistantPrefix());
        assertEquals("", TranscriptionPrompt.of(src, "xx", 0, "").assistantPrefix());
        assertEquals("", TranscriptionPrompt.of(src, "", 0, "").assistantPrefix());
        TranscriptionPrompt p = TranscriptionPrompt.of(src, "", 0, "names: Ann");
        assertEquals("names: Ann", p.system());
        assertEquals("", p.user());
        assertTrue(p.hasContext());
    }
    
    @Test
    @DisplayName("Should give Cohere Transcribe the language, or unklang")
    void shouldUseCohere() {
        String src = "<|startofcontext|><|startoftranscript|>";
        assertEquals("<|verbatim|><|unklang|>", TranscriptionPrompt.of(src, "", 0, "").system());
        assertEquals("<|verbatim|><|fr|>", TranscriptionPrompt.of(src, "FR", 0, "").system());
    }
}
