package ffm.llama.model;

import ffm.llama.utils.GgufTensors;

import java.io.IOException;
import java.nio.BufferUnderflowException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/**
 * Tells which weights of a model matter most, so that quantizing keeps those more exact. {@code llama-imatrix} of
 * llama.cpp makes them from a text, and many model pages offer one for download.
 *
 * @param values      Average squared input of each weight column, by tensor
 * @param activations Average input, by tensor. Only newer files have it. It helps when quantizing to a target size
 */
public record ImportanceMatrix(Map<String, float[]> values, Map<String, float[]> activations) {
    
    public ImportanceMatrix {
        if (values.isEmpty()) throw new IllegalArgumentException("The importance matrix is empty");
        values = Map.copyOf(values);
        activations = Map.copyOf(activations);
    }
    
    /**
     * Load a file in the GGUF format or the older one, which often ends in {@code .dat} or {@code .imatrix}
     */
    public static ImportanceMatrix load(Path path) throws IOException {
        Optional<Map<String, float[]>> tensors = GgufTensors.read(path);
        return tensors.isPresent() ? fromTensors(path, tensors.get()) : readOldFormat(path);
    }
    
    private static ImportanceMatrix fromTensors(Path path, Map<String, float[]> tensors) throws IOException {
        Map<String, float[]> values = new HashMap<>();
        Map<String, float[]> activations = new HashMap<>();
        for (Map.Entry<String, float[]> tensor : tensors.entrySet()) {
            if (!tensor.getKey().endsWith(".in_sum2")) continue;
            String name = tensor.getKey().substring(0, tensor.getKey().length() - ".in_sum2".length());
            float[] counts = tensors.get(name + ".counts");
            if (counts == null) throw new IOException("No counts for " + name + " in " + path);
            if (counts.length == 0 || tensor.getValue().length == 0) continue;
            // For a part that was never used, llama.cpp treats all weights the same
            values.put(name, average(tensor.getValue(), counts, 1));
            float[] sums = tensors.get(name + ".in_sum");
            if (sums != null && sums.length == tensor.getValue().length) activations.put(name, average(sums, counts, 0));
        }
        if (values.isEmpty()) throw new IOException("Not an importance matrix: " + path);
        return new ImportanceMatrix(values, activations);
    }
    
    private static float[] average(float[] sums, float[] counts, float unused) {
        int size = sums.length / counts.length;
        float[] result = new float[sums.length];
        for (int i = 0; i < size * counts.length; i++) {
            float count = counts[i / size];
            result[i] = count > 0 ? sums[i] / count : unused;
        }
        return result;
    }
    
    private static ImportanceMatrix readOldFormat(Path path) throws IOException {
        ByteBuffer file = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
        try {
            Map<String, float[]> values = new HashMap<>();
            for (int entries = file.getInt(); entries > 0; entries--) {
                byte[] name = new byte[checkedSize(file.getInt(), file.remaining())];
                file.get(name);
                int calls = file.getInt();
                float[] sums = new float[checkedSize(file.getInt(), file.remaining() / Float.BYTES)];
                for (int i = 0; i < sums.length; i++) sums[i] = calls > 0 ? file.getFloat() / calls : file.getFloat();
                values.put(new String(name, StandardCharsets.UTF_8), sums);
            }
            return new ImportanceMatrix(values, Map.of());
        } catch (BufferUnderflowException | IllegalArgumentException e) {
            throw new IOException("Not an importance matrix: " + path, e);
        }
    }
    
    private static int checkedSize(int size, int available) {
        if (size < 1 || size > available) throw new IllegalArgumentException("Invalid size " + size);
        return size;
    }
}
