package ffm.llama.multimodal;

import ffm.llama.enums.FlashAttentionType;

/**
 * Settings for a {@link MultimodalProjector}. A setting left unset keeps llama.cpp's default.
 *
 * @param useGpu          whether to run the projector on a GPU, true by default
 * @param device          the name of the device to run it on, as {@link ffm.llama.model.ComputeDevice} lists it, or null for the first GPU
 * @param threads         CPU threads for the parts that run on the CPU, or 0 for llama.cpp's default of 4
 * @param mediaMarker     the text that marks where an image or audio goes in a prompt, or null for {@link MultimodalProjector#defaultMarker()}
 * @param flashAttention  flash attention for the projector, or null for AUTO
 * @param warmup          whether to run a trial image when loading, which finds problems early but takes a moment, true by default
 * @param imageMinTokens  the fewest tokens an image becomes, for models that pick the number themselves, or 0 for the model's own choice
 * @param imageMaxTokens  the most tokens an image becomes, or 0 for the model's own choice
 * @param batchMaxTokens  the most image tokens to encode at once, or 0 for llama.cpp's default of 1024
 * @param printTimings    whether llama.cpp reports how long each image took, in its log
 */
public record ProjectorConfig(boolean useGpu, String device, int threads, String mediaMarker, FlashAttentionType flashAttention,
                              boolean warmup, int imageMinTokens, int imageMaxTokens, int batchMaxTokens, boolean printTimings) {
    
    public ProjectorConfig {
        if (threads < 0) throw new IllegalArgumentException("threads must not be negative");
        if (imageMinTokens < 0 || imageMaxTokens < 0) throw new IllegalArgumentException("Image token limits must not be negative");
        if (imageMaxTokens > 0 && imageMinTokens > imageMaxTokens) {
            throw new IllegalArgumentException("imageMinTokens must not be above imageMaxTokens");
        }
        if (batchMaxTokens < 0) throw new IllegalArgumentException("batchMaxTokens must not be negative");
        if (mediaMarker != null && mediaMarker.isEmpty()) throw new IllegalArgumentException("mediaMarker must not be empty");
    }
    
    /** @return llama.cpp's defaults */
    public static ProjectorConfig defaults() {
        return builder().build();
    }
    
    public static Builder builder() {
        return new Builder();
    }
    
    public static final class Builder {
        private boolean useGpu = true;
        private String device;
        private int threads;
        private String mediaMarker;
        private FlashAttentionType flashAttention;
        private boolean warmup = true;
        private int imageMinTokens;
        private int imageMaxTokens;
        private int batchMaxTokens;
        private boolean printTimings;
        
        private Builder() {}
        
        public Builder useGpu(boolean useGpu) { this.useGpu = useGpu; return this; }
        public Builder device(String device) { this.device = device; return this; }
        public Builder threads(int threads) { this.threads = threads; return this; }
        public Builder mediaMarker(String mediaMarker) { this.mediaMarker = mediaMarker; return this; }
        public Builder flashAttention(FlashAttentionType flashAttention) { this.flashAttention = flashAttention; return this; }
        public Builder warmup(boolean warmup) { this.warmup = warmup; return this; }
        public Builder imageTokens(int min, int max) { this.imageMinTokens = min; this.imageMaxTokens = max; return this; }
        public Builder batchMaxTokens(int batchMaxTokens) { this.batchMaxTokens = batchMaxTokens; return this; }
        public Builder printTimings(boolean printTimings) { this.printTimings = printTimings; return this; }
        
        public ProjectorConfig build() {
            return new ProjectorConfig(useGpu, device, threads, mediaMarker, flashAttention, warmup,
                    imageMinTokens, imageMaxTokens, batchMaxTokens, printTimings);
        }
    }
}
