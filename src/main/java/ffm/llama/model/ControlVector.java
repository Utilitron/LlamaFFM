package ffm.llama.model;

import ffm.llama.utils.GgufTensors;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * A control vector steers a model in one direction, such as a happier tone, by adding numbers to the output of
 * its layers. {@code llama-cvector-generator} of llama.cpp makes them.
 */
public final class ControlVector {
    
    private final int embeddingSize;
    // For each layer in order, starting with layer 1. Layer 0 cannot be steered
    private final float[] values;
    
    private ControlVector(int embeddingSize, float[] values) {
        this.embeddingSize = embeddingSize;
        this.values = values;
    }
    
    /**
     * Create a control vector from the numbers for each layer. Layers count from 1.
     */
    public static ControlVector of(Map<Integer, float[]> directions) {
        if (directions.isEmpty()) throw new IllegalArgumentException("A control vector needs at least one layer");
        int size = directions.values().iterator().next().length;
        int layers = 0;
        for (Map.Entry<Integer, float[]> direction : directions.entrySet()) {
            if (direction.getKey() < 1) throw new IllegalArgumentException("Invalid control vector layer: " + direction.getKey());
            if (size == 0 || direction.getValue().length != size) throw new IllegalArgumentException("The layers of a control vector must have the same size");
            layers = Math.max(layers, direction.getKey());
        }
        float[] values = new float[Math.multiplyExact(layers, size)];
        directions.forEach((layer, direction) -> System.arraycopy(direction, 0, values, (layer - 1) * size, size));
        return new ControlVector(size, values);
    }
    
    /**
     * Load a control vector from a GGUF file.
     */
    public static ControlVector load(Path path) throws IOException {
        Map<Integer, float[]> directions = new HashMap<>();
        for (Map.Entry<String, float[]> tensor : GgufTensors.read(path).orElseThrow(() -> new IOException("Not a GGUF file: " + path)).entrySet()) {
            if (!tensor.getKey().matches("direction\\.\\d{1,6}")) {
                throw new IOException("Not a control vector: " + path + " has the tensor " + tensor.getKey());
            }
            directions.put(Integer.parseInt(tensor.getKey().substring("direction.".length())), tensor.getValue());
        }
        return of(directions);
    }
    
    /** Change the strength. A negative one steers the other way */
    public ControlVector times(float strength) {
        if (!Float.isFinite(strength)) throw new IllegalArgumentException("Invalid strength: " + strength);
        float[] scaled = values.clone();
        for (int i = 0; i < scaled.length; i++) scaled[i] *= strength;
        return new ControlVector(embeddingSize, scaled);
    }
    
    /** Combine two control vectors for the same model */
    public ControlVector plus(ControlVector other) {
        if (embeddingSize != other.embeddingSize) throw new IllegalArgumentException("The control vectors are for different models");
        float[] sum = Arrays.copyOf(values, Math.max(values.length, other.values.length));
        for (int i = 0; i < other.values.length; i++) sum[i] += other.values[i];
        return new ControlVector(embeddingSize, sum);
    }
    
    public int getEmbeddingSize() {
        return embeddingSize;
    }
    
    /** Highest layer that this vector steers */
    public int getLastLayer() {
        return values.length / embeddingSize;
    }
    
    /** The numbers for all layers up to {@code layers}, starting with layer 1 */
    public float[] toArray(int layers) {
        return Arrays.copyOf(values, layers * embeddingSize);
    }
}
