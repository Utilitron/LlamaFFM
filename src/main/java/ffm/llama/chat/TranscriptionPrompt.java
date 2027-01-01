package ffm.llama.chat;

import ffm.llama.model.LlamaModel;

import java.util.Locale;
import java.util.Map;

/**
 * The prompt that sets a model to write down an audio file, as llama.cpp's {@code common_chat_get_asr_prompt}. Put
 * {@link #system} in a system message if it is not empty, and the audio with {@link #user} in the user message, the
 * audio first if {@link #mediaFirst}. Start the answer with {@link #assistantPrefix}.
 *
 * @param system            the system message, or empty for none
 * @param user              the user's text beside the audio
 * @param hasLanguage       the prompt already names the language, so add nothing for it
 * @param hasContext        the prompt already holds the context, so add nothing for it
 * @param mediaFirst        the audio goes before the user's text
 * @param needsAudioLength  the user's text names the audio's length, so give it
 * @param assistantPrefix   the start of the answer, to put in the prompt
 */
public record TranscriptionPrompt(String system, String user, boolean hasLanguage, boolean hasContext, boolean mediaFirst,
                                  boolean needsAudioLength, String assistantPrefix) {
    
    /** For a model's own template */
    public static TranscriptionPrompt of(LlamaModel model, String language, double audioLength, String context) {
        return of(model.getChatTemplate(), language, audioLength, context);
    }
    
    /**
     * @param template    the model's chat template, or null
     * @param language    a language code such as {@code en}, or empty to let the model tell
     * @param audioLength the audio's length in seconds, or 0 if not known
     * @param context     what the user adds, such as names, for the models that take it; or empty
     */
    public static TranscriptionPrompt of(String template, String language, double audioLength, String context) {
        language = language == null ? "" : language;
        context = context == null ? "" : context;
        String src = template == null ? "" : template;
        if (src.contains("<|tool_list_start|>") && src.contains("<|tool_list_end|>")) {
            // LFM2
            return new TranscriptionPrompt("Perform ASR.", "", false, false, false, false, "");
        }
        if (src.contains("<additional_tools>")) {
            // LFM3-Audio: without a language the model tells it
            String system = language.isEmpty() ? "Perform ASR." : "Perform ASR in " + lfm3Language(language) + ".";
            return new TranscriptionPrompt(system, "", true, false, false, false, "");
        }
        if (src.contains("transcribes audio input into text output in JSON format")) {
            // VibeVoice ASR: without the length the model does not know where the audio ends, and loops
            String keys = "transcribe it with these keys: Start time, End time, Speaker ID, Content";
            String user = context.isEmpty()
                    ? String.format(Locale.ROOT, "\nThis is a %.2f seconds audio, please %s", audioLength, keys)
                    : String.format(Locale.ROOT, "\nThis is a %.2f seconds audio, with extra info: %s\n\nPlease %s", audioLength, context, keys);
            return new TranscriptionPrompt("", user, false, !context.isEmpty(), true, true, "");
        }
        if (src.contains("<asr_text>")) {
            // Qwen3-ASR: the context goes in the system turn, and a known language starts the answer
            String name = language.isEmpty() ? "" : qwen3Language(language);
            return new TranscriptionPrompt(context, "", true, true, false, false, name.isEmpty() ? "" : "language " + name + "<asr_text>");
        }
        if (src.contains("<|startofcontext|><|startoftranscript|>")) {
            // Cohere Transcribe 2: without a language the model tells it, and it takes no context
            String system = "<|verbatim|><|" + (language.isEmpty() ? "unklang" : language.toLowerCase(Locale.ROOT)) + "|>";
            return new TranscriptionPrompt(system, "", true, true, false, false, "");
        }
        return new TranscriptionPrompt("", "Transcribe audio to text", false, false, false, false, "");
    }
    
    private static final Map<String, String> LFM3_LANGUAGES = Map.ofEntries(
            Map.entry("ar", "Arabic"), Map.entry("da", "Danish"), Map.entry("de", "German"), Map.entry("el", "Greek"),
            Map.entry("en", "English"), Map.entry("es", "Spanish"), Map.entry("fi", "Finnish"), Map.entry("fr", "French"),
            Map.entry("he", "Hebrew"), Map.entry("it", "Italian"), Map.entry("ja", "Japanese"), Map.entry("ko", "Korean"),
            Map.entry("nl", "Dutch"), Map.entry("pl", "Polish"), Map.entry("pt", "Portuguese"), Map.entry("sv", "Swedish"),
            Map.entry("tr", "Turkish"), Map.entry("zh", "Chinese"));
    
    private static final Map<String, String> QWEN3_LANGUAGES = Map.ofEntries(
            Map.entry("ar", "Arabic"), Map.entry("cs", "Czech"), Map.entry("da", "Danish"), Map.entry("de", "German"),
            Map.entry("el", "Greek"), Map.entry("en", "English"), Map.entry("es", "Spanish"), Map.entry("fa", "Persian"),
            Map.entry("fi", "Finnish"), Map.entry("fil", "Filipino"), Map.entry("fr", "French"), Map.entry("hi", "Hindi"),
            Map.entry("hu", "Hungarian"), Map.entry("id", "Indonesian"), Map.entry("it", "Italian"), Map.entry("ja", "Japanese"),
            Map.entry("ko", "Korean"), Map.entry("mk", "Macedonian"), Map.entry("ms", "Malay"), Map.entry("nl", "Dutch"),
            Map.entry("pl", "Polish"), Map.entry("pt", "Portuguese"), Map.entry("ro", "Romanian"), Map.entry("ru", "Russian"),
            Map.entry("sv", "Swedish"), Map.entry("th", "Thai"), Map.entry("tl", "Filipino"), Map.entry("tr", "Turkish"),
            Map.entry("vi", "Vietnamese"), Map.entry("yue", "Cantonese"), Map.entry("zh", "Chinese"));
    
    /** A language code as LFM3-Audio names it, or the code itself if it is not one of its languages */
    private static String lfm3Language(String language) {
        return LFM3_LANGUAGES.getOrDefault(language.toLowerCase(Locale.ROOT), language);
    }
    
    /** A language code or name, such as en-US, as Qwen3-ASR names it, or empty if it is not one of its languages */
    private static String qwen3Language(String language) {
        int cut = indexOfAny(language, "-_");
        String code = (cut < 0 ? language : language.substring(0, cut)).toLowerCase(Locale.ROOT);
        String name = QWEN3_LANGUAGES.get(code);
        if (name != null) return name;
        for (String known : QWEN3_LANGUAGES.values()) {
            if (known.toLowerCase(Locale.ROOT).equals(code)) return known;
        }
        return "";
    }
    
    private static int indexOfAny(String s, String chars) {
        for (int i = 0; i < s.length(); i++) {
            if (chars.indexOf(s.charAt(i)) >= 0) return i;
        }
        return -1;
    }
}
