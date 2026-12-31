package ffm.llama.model;

/**
 * What kind of model this is, and its dimensions
 *
 * @param name                 Architecture name, such as {@code llama}
 * @param quantization         Quantization of the file, such as {@code Q4_K - Medium}
 * @param hasEncoder           Whether the input goes through an encoder first, as in T5
 * @param hasDecoder           Whether the model generates text
 * @param recurrent            Whether it keeps a running state instead of a KV cache, as in Mamba
 * @param hybrid               Whether it mixes recurrent and attention layers
 * @param diffusion            Whether it generates by diffusion
 * @param decoderStartToken    First token for the decoder of an encoder-decoder model, or -1
 * @param inputEmbeddingSize   Size of an input embedding
 * @param outputEmbeddingSize  Size of an output embedding
 * @param headCount            Attention heads
 * @param kvHeadCount          Key and value heads, fewer than {@code headCount} with grouped-query attention
 * @param slidingWindow        Size of the attention window in tokens, or 0 if the model has none
 * @param slidingWindowLayers  Number of layers that use the window, or -1 if the llama.cpp build is too old to tell
 * @param mtpLayers            Number of multi-token prediction layers, for speculative decoding
 * @param ropeFrequencyScale   RoPE frequency scaling factor the model was trained with
 */
public record ModelArchitecture(
        String name,
        String quantization,
        boolean hasEncoder,
        boolean hasDecoder,
        boolean recurrent,
        boolean hybrid,
        boolean diffusion,
        int decoderStartToken,
        int inputEmbeddingSize,
        int outputEmbeddingSize,
        int headCount,
        int kvHeadCount,
        int slidingWindow,
        int slidingWindowLayers,
        int mtpLayers,
        float ropeFrequencyScale
) {}
