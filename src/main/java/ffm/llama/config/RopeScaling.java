package ffm.llama.config;

/**
 * Stretches a model's position encoding (RoPE), to use it with a longer context than it was trained for
 *
 * @param type            Scaling method
 * @param frequencyBase   Base frequency, 0 = from the model
 * @param frequencyScale  1 divided by how many times longer the context gets, 0 = from the model
 * @param extFactor       YaRN extrapolation mix factor, negative = from the model
 * @param attnFactor      YaRN attention scaling factor, negative = from the model
 * @param betaFast        YaRN low correction dimension, negative = from the model
 * @param betaSlow        YaRN high correction dimension, negative = from the model
 * @param originalContext Context size the model was trained for, for YaRN, 0 = from the model
 */
public record RopeScaling(
        Type type,
        float frequencyBase,
        float frequencyScale,
        float extFactor,
        float attnFactor,
        float betaFast,
        float betaSlow,
        int originalContext
) {
    /** llama_rope_scaling_type */
    public enum Type {
        /** As the model file says */
        UNSPECIFIED(-1),
        NONE(0),
        LINEAR(1),
        YARN(2),
        LONGROPE(3);
        
        private final int value;
        
        Type(int value) {this.value = value;}
        
        public int getValue() {return value;}
    }
    
    public RopeScaling {
        if (type == null) throw new IllegalArgumentException("type is required");
        if (!(frequencyBase >= 0 && Float.isFinite(frequencyBase))) throw new IllegalArgumentException("frequencyBase must be finite and not negative");
        if (!(frequencyScale >= 0 && Float.isFinite(frequencyScale))) throw new IllegalArgumentException("frequencyScale must be finite and not negative");
        if (originalContext < 0) throw new IllegalArgumentException("originalContext must not be negative");
    }
    
    /** Linear scaling to {@code factor} times the trained context */
    public static RopeScaling linear(float factor) {
        return new RopeScaling(Type.LINEAR, 0, scale(factor), -1, -1, -1, -1, 0);
    }
    
    /** YaRN scaling to {@code factor} times the trained context */
    public static RopeScaling yarn(float factor) {
        return new RopeScaling(Type.YARN, 0, scale(factor), -1, -1, -1, -1, 0);
    }
    
    private static float scale(float factor) {
        if (!(factor > 0 && Float.isFinite(factor))) throw new IllegalArgumentException("factor must be finite and greater than 0");
        return 1 / factor;
    }
}
