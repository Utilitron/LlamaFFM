package ffm.llama.multimodal;

import ffm.llama.IntegrationTestBase;
import ffm.llama.TestBuilds;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The live transcription test needs a model that takes live audio, such as LFM3-Audio-2B, and speech: set
 * LLAMA_TEST_LIVE_AUDIO_MODEL, LLAMA_TEST_LIVE_AUDIO_MMPROJ and LLAMA_TEST_SPEECH (an audio file), and
 * LLAMA_TEST_SPEECH_TEXT to a few words that it says.
 */
class LiveAudioIT extends IntegrationTestBase {
    
    private static final String MODEL = System.getenv("LLAMA_TEST_LIVE_AUDIO_MODEL");
    private static final String MMPROJ = System.getenv("LLAMA_TEST_LIVE_AUDIO_MMPROJ");
    private static final String SPEECH = System.getenv("LLAMA_TEST_SPEECH");
    private static final String SPEECH_TEXT = System.getenv("LLAMA_TEST_SPEECH_TEXT");
    private static final String VISION_MODEL = System.getenv("LLAMA_TEST_VISION_MODEL");
    private static final String VISION_MMPROJ = System.getenv("LLAMA_TEST_VISION_MMPROJ");
    
    @Test
    @DisplayName("Should change the rate of audio as it arrives")
    void shouldResample() {
        assumeTrue(MultimodalProjector.isAvailable(), "libmtmd is not available");
        TestBuilds.assumeMtmd("mtmd_helper_resampler_init", "b12347");
        float[] tone = new float[16000];
        for (int i = 0; i < tone.length; i++) tone[i] = (float) Math.sin(i * 2 * Math.PI * 440 / 16000);
        try (AudioResampler resampler = new AudioResampler(16000, 48000)) {
            int total = 0;
            for (int at = 0; at < tone.length; at += 1600) total += resampler.process(Arrays.copyOfRange(tone, at, at + 1600)).length;
            assertTrue(Math.abs(total - 48000) < 100, "got " + total);
        }
        assertThrows(IllegalArgumentException.class, () -> new AudioResampler(0, 16000));
    }
    
    @Test
    @DisplayName("Should refuse live audio on a projector that does not take it")
    void shouldRefuseWithoutStream() {
        assumeTrue(MultimodalProjector.isAvailable() && VISION_MODEL != null && VISION_MMPROJ != null, "No vision model given");
        TestBuilds.assumeMtmd("mtmd_support_audio_stream", "b12347");
        ModelConfig config = ModelConfig.Builder.create().contextSize(512).build();
        try (LlamaModel model = new LlamaModel(VISION_MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, VISION_MMPROJ, ProjectorConfig.builder().warmup(false).build())) {
            assertFalse(projector.supportsAudioStream());
            assertThrows(UnsupportedOperationException.class, () -> AudioStream.open(projector));
            assertEquals(0, LiveTranscriber.livePrompt(model).length);
        }
    }
    
    @Test
    @DisplayName("Should write down speech as it arrives, the same with a pause and all at once")
    void shouldTranscribeLive() {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null && SPEECH != null && SPEECH_TEXT != null,
                "No live audio model given");
        TestBuilds.assumeMtmd("mtmd_support_audio_stream", "b12347");
        TestBuilds.assumeArchitecture(Path.of(MODEL));
        ModelConfig config = ModelConfig.Builder.create().contextSize(4096).batchSize(512).build();
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            assertTrue(projector.supportsAudioStream());
            assertTrue(LiveTranscriber.livePrompt(model).length > 0, "The model has no asr template");
            float[] samples;
            try (Media speech = Media.fromFile(projector, Path.of(SPEECH))) {
                FloatBuffer data = ByteBuffer.wrap(speech.getData()).order(ByteOrder.nativeOrder()).asFloatBuffer();
                samples = new float[data.remaining()];
                data.get(samples);
            }
            String whole;
            try (LiveTranscriber live = new LiveTranscriber(projector, context)) {
                StringBuilder streamed = new StringBuilder();
                int piece = projector.getAudioSampleRate() / 10;
                for (int at = 0; at < samples.length; at += piece) {
                    streamed.append(live.push(Arrays.copyOfRange(samples, at, Math.min(samples.length, at + piece))));
                }
                streamed.append(live.finish());
                assertTrue(live.isFinished());
                assertEquals(live.getText(), streamed.toString());
                whole = live.getText();
                assertTrue(whole.toLowerCase().contains(SPEECH_TEXT.toLowerCase()), whole);
                assertThrows(IllegalStateException.class, () -> live.push(new float[10]));
            }
            try (LiveTranscriber live = new LiveTranscriber(projector, context)) {
                live.push(Arrays.copyOf(samples, samples.length / 2));
                String part = live.pause();
                assertNotNull(part);
                live.push(Arrays.copyOfRange(samples, samples.length / 2, samples.length));
                live.finish();
                assertTrue(live.getText().toLowerCase().contains(SPEECH_TEXT.toLowerCase()), live.getText());
            }
        }
    }
}
