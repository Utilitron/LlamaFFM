package ffm.llama.model;

import ffm.llama.binding.AdapterBindings;
import ffm.llama.utils.NativeMemoryUtils;

import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * A control vector steers a model in one direction, such as a happier tone, by adding numbers to the output of
 * its layers. {@code llama-cvector-generator} of llama.cpp makes them.
 */
public final class ControlVector {
    
    private static final int GGML_TYPE_F32 = 0;
    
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
        if (!Files.isRegularFile(path)) throw new IOException("No such file: " + path);
        MemorySegment gguf = null;
        try (FileChannel file = FileChannel.open(path)) {
            gguf = AdapterBindings.openGguf(path.toString());
            if (gguf.address() == 0) throw new IOException("Not a GGUF file: " + path);
            
            long start = (long) AdapterBindings.gguf_get_data_offset.invoke(gguf);
            long count = (long) AdapterBindings.gguf_get_n_tensors.invoke(gguf);
            Map<Integer, float[]> directions = new HashMap<>();
            for (long i = 0; i < count; i++) {
                String name = NativeMemoryUtils.readCString((MemorySegment) AdapterBindings.gguf_get_tensor_name.invoke(gguf, i));
                if (!name.matches("direction\\.\\d{1,6}") || (int) AdapterBindings.gguf_get_tensor_type.invoke(gguf, i) != GGML_TYPE_F32) {
                    throw new IOException("Not a control vector: " + path + " has the tensor " + name);
                }
                long size = (long) AdapterBindings.gguf_get_tensor_size.invoke(gguf, i);
                long offset = start + (long) AdapterBindings.gguf_get_tensor_offset.invoke(gguf, i);
                if (offset + size > file.size()) throw new EOFException("The file is incomplete: " + path);
                ByteBuffer buffer = ByteBuffer.allocate(Math.toIntExact(size)).order(ByteOrder.LITTLE_ENDIAN);
                while (buffer.hasRemaining()) {
                    if (file.read(buffer, offset + buffer.position()) < 0) throw new EOFException("The file is incomplete: " + path);
                }
                float[] direction = new float[buffer.capacity() / Float.BYTES];
                buffer.flip().asFloatBuffer().get(direction);
                directions.put(Integer.parseInt(name.substring("direction.".length())), direction);
            }
            return of(directions);
        } catch (IOException | RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to read control vector " + path, t);
        } finally {
            if (gguf != null && gguf.address() != 0) {
                try {
                    AdapterBindings.gguf_free.invoke(gguf);
                } catch (Throwable ignored) { }
            }
        }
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
