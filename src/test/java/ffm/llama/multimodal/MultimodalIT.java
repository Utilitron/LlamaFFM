package ffm.llama.multimodal;

import ffm.llama.IntegrationTestBase;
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
