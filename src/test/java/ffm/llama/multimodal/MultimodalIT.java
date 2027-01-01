package ffm.llama.multimodal;

import ffm.llama.IntegrationTestBase;
import ffm.llama.TestBuilds;
import ffm.llama.binding.MtmdBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationSession;
import ffm.llama.speculative.NgramDrafter;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The tests with a model need a vision model and its projector, such as SmolVLM-256M-Instruct:
 * set LLAMA_TEST_VISION_MODEL and LLAMA_TEST_VISION_MMPROJ to their paths.
 */
class MultimodalIT extends IntegrationTestBase {
    
    private static final String MODEL = System.getenv("LLAMA_TEST_VISION_MODEL");
    private static final String MMPROJ = System.getenv("LLAMA_TEST_VISION_MMPROJ");
    
    @Test
    @DisplayName("Should make media from pixels and samples")
    void shouldMakeMedia() {
        assumeTrue(MultimodalProjector.isAvailable(), "libmtmd is not available");
        assertEquals("<__media__>", MultimodalProjector.defaultMarker());
        
        byte[] rgb = new byte[2 * 3 * 3];
        rgb[0] = (byte) 255;
        try (Media image = Media.fromRgb(2, 3, rgb)) {
            assertFalse(image.isAudio());
            assertEquals(2, image.getWidth());
            assertEquals(3, image.getHeight());
            assertArrayEquals(rgb, image.getData());
            image.setId("picture");
            assertEquals("picture", image.getId());
        }
        
        float[] samples = {0f, 0.5f, -0.5f};
        try (Media audio = Media.fromAudio(samples)) {
            assertTrue(audio.isAudio());
            assertEquals(3, audio.getWidth());
            ByteBuffer data = ByteBuffer.wrap(audio.getData()).order(ByteOrder.nativeOrder());
            assertEquals(0.5f, data.getFloat(4));
        }
        
        // Reading what a file holds came with b13576, after images and audio
        if (!MtmdBindings.has("mtmd_helper_get_media_meta")) return;
        byte[] notMedia = "plain text".getBytes();
        assertEquals(Media.Info.Type.UNKNOWN, Media.probe(notMedia, VideoOptions.defaults().withDecoder(file -> null)).type());
        
        assertThrows(IllegalArgumentException.class, () -> Media.fromRgb(2, 2, rgb));
        assertThrows(IllegalArgumentException.class, () -> Media.fromAudio(new float[0]));
    }
    
    @Test
    @DisplayName("Should refuse libmtmd older than b10660 with a reason")
    void shouldExplainMissingLibrary() {
        assumeTrue(!MultimodalProjector.isAvailable());
        UnsupportedOperationException e = assertThrows(UnsupportedOperationException.class, MultimodalProjector::defaultMarker);
        assertTrue(e.getMessage().contains("libmtmd"), e.getMessage());
    }
    
    @Test
    @DisplayName("Should describe an image")
    void shouldDescribeImage(@TempDir Path directory) throws Exception {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No vision model given");
        Path file = directory.resolve("circle.png");
        BufferedImage picture = new BufferedImage(256, 256, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = picture.createGraphics();
        graphics.setColor(Color.WHITE);
        graphics.fillRect(0, 0, 256, 256);
        graphics.setColor(Color.RED);
        graphics.fillOval(48, 48, 160, 160);
        graphics.dispose();
        ImageIO.write(picture, "png", file.toFile());
        
        MultimodalProjector.Capabilities capabilities = MultimodalProjector.capabilities(MMPROJ);
        assertTrue(capabilities.vision());
        
        ModelConfig config = ModelConfig.Builder.create().contextSize(2048).batchSize(1024).build();
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             Media image = Media.fromFile(projector, file);
             LlamaContext context = new LlamaContext(model, config)) {
            assertTrue(projector.supportsVision());
            assertEquals(256, image.getWidth());
            assertEquals(64, image.getId().length(), "A file's id is its SHA-256");
            
            String text = "<|im_start|>User:" + projector.getMarker() + "What color is the circle?<end_of_utterance>\nAssistant:";
            assertThrows(IllegalArgumentException.class, () -> projector.tokenize(text + projector.getMarker(), image));
            
            try (MediaPrompt prompt = projector.tokenize(text, image);
                 GenerationSession session = GenerationSession.builder().model(model).context(context)
                         .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
                List<MediaPrompt.Chunk> chunks = prompt.getChunks();
                assertEquals(MediaPrompt.ChunkType.TEXT, chunks.getFirst().type());
                assertTrue(chunks.stream().anyMatch(c -> c.type() == MediaPrompt.ChunkType.IMAGE && c.id().equals(image.getId())));
                int tokens = chunks.stream().mapToInt(MediaPrompt.Chunk::tokenCount).sum();
                assertEquals(tokens, prompt.getTokenCount());
                
                assertEquals(prompt.getPositionCount(), session.prefill(projector, prompt));
                assertEquals(prompt.getPositionCount(), session.getCachePosition());
                String answer = session.generateToString(20);
                assertTrue(answer.toLowerCase().contains("red"), answer);
                
                // Guesses see only the text after the image, and change nothing
                try (LlamaContext other = new LlamaContext(model, config);
                     GenerationSession guessing = GenerationSession.builder().model(model).context(other)
                             .sampler(LlamaSampler.SamplerConfig.greedy()).drafter(new NgramDrafter(), 8).build()) {
                    guessing.prefill(projector, prompt);
                    assertEquals(answer, guessing.generateToString(20));
                }
            }
        }
    }
    
    /** A red video of eight frames, from Java */
    private static final class RedVideo implements VideoDecoder {
        volatile boolean closed;
        volatile int frames;
        
        @Override
        public Video open(byte[] file) {
            if (file.length < 4 || file[0] != 'R' || file[1] != 'E' || file[2] != 'D') return null;
            return new Video() {
                @Override public int width() { return 128; }
                @Override public int height() { return 128; }
                @Override public float fps() { return 4; }
                @Override public int frameCount() { return 8; }
                
                @Override
                public boolean readFrame(byte[] rgb, int width, int height) {
                    if (frames >= 8) return false;
                    frames++;
                    if (rgb != null) {
                        for (int i = 0; i < rgb.length; i += 3) rgb[i] = (byte) 255;
                    }
                    return true;
                }
                
                @Override
                public void close() {
                    closed = true;
                }
            };
        }
    }
    
    @Test
    @DisplayName("Should read a video with a decoder of the application's own, into one prompt only")
    void shouldReadVideoWithOwnDecoder() {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No vision model given");
        TestBuilds.assumeMtmd("mtmd_helper_get_media_meta", "b13576");
        ModelConfig config = ModelConfig.Builder.create().contextSize(4096).batchSize(2048).build();
        RedVideo decoder = new RedVideo();
        byte[] file = "RED video".getBytes();
        VideoOptions options = VideoOptions.defaults().withDecoder(decoder).withTimestampInterval(1000);
        assertEquals(Media.Info.Type.VIDEO, Media.probe(file, options).type());
        assertEquals(8, Media.probe(file, options).frameCount());
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            String text = "<|im_start|>User:" + projector.getMarker() + "What color is this video?<end_of_utterance>\nAssistant:";
            try (Media video = Media.fromBytes(projector, file, options);
                 MediaPrompt prompt = projector.tokenize(text, video);
                 GenerationSession session = GenerationSession.builder().model(model).context(context)
                         .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
                assertTrue(video.isVideo());
                assertEquals(8, decoder.frames);
                assertTrue(prompt.getChunks().stream().filter(c -> c.type() == MediaPrompt.ChunkType.IMAGE).count() >= 8);
                String written = prompt.getChunks().stream().filter(c -> c.type() == MediaPrompt.ChunkType.TEXT)
                        .map(c -> model.detokenize(c.tokens(), true, false)).reduce("", String::concat);
                assertTrue(written.contains("[0m1.00s]"), written);
                assertThrows(IllegalStateException.class, () -> projector.tokenize(text, video));
                
                session.prefill(projector, prompt);
                String answer = session.generateToString(20);
                assertTrue(answer.toLowerCase().contains("red"), answer);
            }
            assertTrue(decoder.closed);
            assertThrows(IllegalArgumentException.class, () -> Media.fromBytes(projector, "not a video".getBytes(), options));
        }
    }
    
    @Test
    @DisplayName("Should read a video file with ffmpeg")
    void shouldReadVideoFile(@TempDir Path directory) throws Exception {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No vision model given");
        Path file = directory.resolve("blue.mp4");
        Process ffmpeg;
        try {
            ffmpeg = new ProcessBuilder("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=128x128:d=2", "-pix_fmt", "yuv420p", file.toString())
                    .redirectErrorStream(true).start();
        } catch (java.io.IOException e) {
            assumeTrue(false, "ffmpeg is not installed");
            return;
        }
        assumeTrue(ffmpeg.waitFor() == 0 && Files.exists(file), "ffmpeg could not make the video");
        TestBuilds.assumeMtmd("mtmd_helper_get_media_meta", "b13576");
        ModelConfig config = ModelConfig.Builder.create().contextSize(4096).batchSize(2048).build();
        try (LlamaModel model = new LlamaModel(MODEL, config);
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build());
             LlamaContext context = new LlamaContext(model, config)) {
            assumeTrue(projector.supportsVideo(), "libmtmd is built without MTMD_VIDEO");
            assertEquals(Media.Info.Type.VIDEO, Media.probe(Files.readAllBytes(file), VideoOptions.defaults()).type());
            String text = "<|im_start|>User:" + projector.getMarker() + "What color is this video?<end_of_utterance>\nAssistant:";
            try (Media video = Media.fromFile(projector, file, VideoOptions.defaults().withFps(2));
                 MediaPrompt prompt = projector.tokenize(text, video);
                 GenerationSession session = GenerationSession.builder().model(model).context(context)
                         .sampler(LlamaSampler.SamplerConfig.greedy()).build()) {
                assertTrue(video.isVideo());
                assertTrue(prompt.getChunks().stream().filter(c -> c.type() == MediaPrompt.ChunkType.IMAGE).count() >= 4);
                session.prefill(projector, prompt);
                String answer = session.generateToString(20);
                assertTrue(answer.toLowerCase().contains("blue"), answer);
            }
        }
    }
    
    @Test
    @DisplayName("Should refuse a file that is not media")
    void shouldRefuseOtherFiles(@TempDir Path directory) throws Exception {
        assumeTrue(MultimodalProjector.isAvailable() && MODEL != null && MMPROJ != null, "No vision model given");
        Path file = Files.writeString(directory.resolve("note.txt"), "not a picture");
        try (LlamaModel model = new LlamaModel(MODEL, ModelConfig.Builder.create().contextSize(512).build());
             MultimodalProjector projector = new MultimodalProjector(model, MMPROJ, ProjectorConfig.builder().warmup(false).build())) {
            assertThrows(IllegalArgumentException.class, () -> Media.fromFile(projector, file));
            assertThrows(IllegalArgumentException.class, () -> Media.fromFile(projector, directory.resolve("missing.png")));
        }
    }
}
