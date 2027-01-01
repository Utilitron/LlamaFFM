package ffm.llama.multimodal;

/**
 * How a model speaks, as llama.cpp's {@code mtmd_helper_gen_audio_inp}. The settings a model does not take must stay
 * at their defaults, or llama.cpp refuses them.
 *
 * @param language         a language code such as {@code en}, or null for the model's default
 * @param voice            one of {@link SpeechSynthesizer.Info#voices()}, or a voice the model's template names (LFM3-Audio:
 *                         {@code female} or {@code male}), or null for the default
 * @param speakerReference audio of a voice to copy, for the models that can, or null
 * @param speakerText      what the speaker reference says, for the models that use it, or null
 * @param topK             of the audio frames, or 0 for llama.cpp's default
 * @param topP             of the audio frames, or 0 for llama.cpp's default
 * @param temperature      of the audio frames: 0 is greedy, and less than 0 the model's own
 * @param seed             of the audio frames, or -1 for a random one
 * @param speed            speaking speed against the model's own pace, 1 for its own
 * @param loudness         in LUFS, less than 0, or 0 for the model's own
 * @param cfgScale         classifier-free guidance of the audio codes, or 0 for the model's own
 * @param flowSteps        steps of the flow-matching solver, fewer is faster, or 0 for the model's own
 * @param maxFrames        the most audio frames to make, or 0 for the model's own limit
 */
public record SpeechOptions(String language, String voice, Media speakerReference, String speakerText, int topK, float topP,
                            float temperature, long seed, float speed, float loudness, float cfgScale, int flowSteps, int maxFrames) {
    
    public static SpeechOptions defaults() {
        return new SpeechOptions(null, null, null, null, 0, 0, -1, -1, 1, 0, 0, 0, 0);
    }
    
    public SpeechOptions withLanguage(String language) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withVoice(String voice) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withSpeakerReference(Media audio, String text) {
        return new SpeechOptions(language, voice, audio, text, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withSampling(int topK, float topP, float temperature, long seed) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withDelivery(float speed, float loudness) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withGuidance(float cfgScale, int flowSteps) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
    
    public SpeechOptions withMaxFrames(int maxFrames) {
        return new SpeechOptions(language, voice, speakerReference, speakerText, topK, topP, temperature, seed, speed, loudness, cfgScale, flowSteps, maxFrames);
    }
}
