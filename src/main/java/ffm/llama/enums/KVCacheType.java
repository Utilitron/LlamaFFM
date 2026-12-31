package ffm.llama.enums;

/**
 * KV cache types supported by the validated llama.cpp build.
 * <p>
 * The native ids are {@code ggml_type} values and must match that build's {@code ggml.h}.
 */
public enum KVCacheType {
    F16("f16", 1, 16, 1.0),           // Standard FP16 (baseline)
    Q8_0("q8_0", 8, 8, 2.0),          // Standard 8-bit integer
    Q4_0("q4_0", 2, 4, 4.0),          // Standard 4-bit
    /**
     * 8-bit floating point (FP8). Unlike the quantized types, it does not need flash attention
     * when used for values. llama.cpp rejects it for some architectures, such as DeepSeek V3.2.
     */
    F8_E4M3("f8_e4m3", 43, 8, 2.0);
    
    private final String llamaCppName;
    private final int nativeId;
    private final double bitsPerWeight;
    private final double compressionRatio;
    
    KVCacheType(String llamaCppName, int nativeId, double bitsPerWeight, double compressionRatio) {
        this.llamaCppName = llamaCppName;
        this.nativeId = nativeId;
        this.bitsPerWeight = bitsPerWeight;
        this.compressionRatio = compressionRatio;
    }
    
    public String getLlamaCppName() {return llamaCppName;}
    
    public int getNativeId() {return nativeId;}
    
    public double getBitsPerWeight() {return bitsPerWeight;}
    
    public double getCompressionRatio() {return compressionRatio;}
    
    /**
     * Estimate VRAM savings for a given context length
     * Formula: contextLength × (16 / bitsPerWeight) × headDim × numHeads × numLayers × 2
     */
    public long estimateVramSavingsMB(int contextLength, int modelSizeB) {
        // Rough approximation for typical architectures
        double baseVramGB = switch (modelSizeB) {
            case 7, 8 -> 4.6;   // 7B/8B models
            case 13, 14 -> 7.2; // 13B/14B models
            case 27, 30 -> 12.5;
            case 70 -> 35.0;
            default -> modelSizeB * 0.5;
        };
        
        double savingsFactor = (1.0 - (bitsPerWeight / 16.0));
        return (long) (baseVramGB * savingsFactor * 1024 * (contextLength / 32768.0));
    }
}
