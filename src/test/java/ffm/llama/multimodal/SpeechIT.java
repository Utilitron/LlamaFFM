package ffm.llama.multimodal;

import ffm.llama.IntegrationTestBase;
import ffm.llama.TestBuilds;
import ffm.llama.binding.MtmdBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationSession;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The speech test needs a model that speaks and hears, such as LFM3-Audio-2B: set LLAMA_TEST_SPEECH_MODEL and
 * LLAMA_TEST_SPEECH_MMPROJ. It speaks a sentence, and has the model write it down again.
 */
class SpeechIT extends IntegrationTestBase {
    
    private static final String MODEL = System.getenv("LLAMA_TEST_SPEECH_MODEL");
    private static final String MMPROJ = System.getenv("LLAMA_TEST_SPEECH_MMPROJ");
    private static final String VISION_MODEL = System.getenv("LLAMA_TEST_VISION_MODEL");
    private static final String VISION_MMPROJ = System.getenv("LLAMA_TEST_VISION_MMPROJ");
    
    @Test
    @DisplayName("Should refuse to speak with a projector that makes no audio")
    void shouldRefuseWithoutSpeech() {
        assumeTrue(MultimodalProjector.isAvailable() && VISION_MODEL != null && VISION_MMPROJ != null, "No vision model given");
        ModelConfig config = ModelConfig.Builder.create().contextSize(512).build();
        try (LlamaModel model = new LlamaModel(VISION_MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, VISION_MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            if (MtmdBindings.SPEECH_PROBLEM == null) assertFalse(SpeechSynthesizer.info(projector).canSpeak());
            else assertThrows(UnsupportedOperationException.class, () -> SpeechSynthesizer.info(projector));
            assertThrows(UnsupportedOperationException.class, () -> new SpeechSynthesizer(projector, context));
            assertEquals("plain", SpeechSynthesizer.prompt(model, "plain", null, null));
        }
    }
    
    @Test
    @DisplayName("Should speak a sentence that the model then hears the same, whole and in pieces")
    void shouldSpeak() {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No speech model given");
        TestBuilds.assumeArchitecture(Path.of(MODEL));
        ModelConfig config = ModelConfig.Builder.create().contextSize(4096).batchSize(512).build();
        if (MtmdBindings.SPEECH_PROBLEM != null) {
            // An older build, whose speech struct LlamaFFM does not know: refused, with the reason
            try (LlamaModel model = new LlamaModel(MODEL, config);
                 MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
                 LlamaContext context = new LlamaContext(model, config)) {
                UnsupportedOperationException refused = assertThrows(UnsupportedOperationException.class,
                        () -> new SpeechSynthesizer(projector, context).close());
                assertEquals(MtmdBindings.SPEECH_PROBLEM, refused.getMessage());
            }
            return;
        }
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            Speech speech;
            Speech streamed;
            AtomicInteger pieces = new AtomicInteger();
            AtomicInteger streamedSamples = new AtomicInteger();
            try (SpeechSynthesizer tts = new SpeechSynthesizer(projector, context)) {
                SpeechSynthesizer.Info info = tts.getInfo();
                assertTrue(info.canSpeak());
                assertTrue(info.sampleRate() > 0);
                SpeechOptions options = SpeechOptions.defaults().withSampling(0, 0, -1, 42);
                speech = tts.speak("The quick brown fox jumps over the lazy dog.", options);
                assertTrue(speech.duration() > 1 && speech.duration() < 15, "duration " + speech.duration());
                assertEquals(info.sampleRate(), speech.sampleRate());
                
                streamed = tts.speak("Good morning everyone.", options, piece -> {
                    pieces.incrementAndGet();
                    streamedSamples.addAndGet(piece.length);
                    return true;
                });
                assertTrue(pieces.get() > 1);
                assertEquals(streamed.samples().length, streamedSamples.get());
                if (!info.voices().isEmpty()) {
                    assertThrows(IllegalArgumentException.class, () -> tts.speak("x", SpeechOptions.defaults().withVoice("no such voice")));
                }
            }
            context.setEmbeddings(false);
            String heard = hear(model, projector, context, speech);
            assertTrue(heard.toLowerCase().contains("lazy dog"), heard);
            assertTrue(hear(model, projector, context, streamed).toLowerCase().contains("morning"), "streamed");
        }
    }
    
    /** Writes down the speech with the same model, as an audio file */
    private static String hear(LlamaModel model, MultimodalProjector projector, LlamaContext context, Speech speech) {
        context.kvCache().clearKvCache();
        String bos = model.tokenToString(model.getSpecialTokens().bos());
        String prompt = bos + "<|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n" + projector.getMarker()
                + "<|im_end|>\n<|im_start|>assistant\n";
        try (Media audio = Media.fromBytes(projector, speech.toWav());
             MediaPrompt tokens = projector.tokenize(prompt, false, java.util.List.of(audio));
             GenerationSession session = GenerationSession.builder().model(model).context(context)
                     .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
            session.prefill(projector, tokens);
            return session.generateToString(60);
        }
    }
}
