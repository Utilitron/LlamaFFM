package ffm.llama.utils;

import ffm.llama.binding.AdapterBindings;

import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/**
 * Reads small GGUF files that hold numbers instead of a model.
 */
public final class GgufTensors {
    
    private static final int GGML_TYPE_F32 = 0;
    
    private GgufTensors() {}
    
    /**
     * Read all tensors, by name
     *
     * @return empty if it is not a GGUF file
     * @throws IOException if the file is incomplete or has tensors that are not 32-bit floats
     */
    public static Optional<Map<String, float[]>> read(Path path) throws IOException {
        if (!Files.isRegularFile(path)) throw new IOException("No such file: " + path);
        MemorySegment gguf = null;
        try (FileChannel file = FileChannel.open(path)) {
            gguf = AdapterBindings.openGguf(path.toString());
            if (gguf.address() == 0) return Optional.empty();
            
            long start = (long) AdapterBindings.gguf_get_data_offset.invoke(gguf);
            long count = (long) AdapterBindings.gguf_get_n_tensors.invoke(gguf);
            Map<String, float[]> tensors = new LinkedHashMap<>();
            for (long i = 0; i < count; i++) {
                String name = NativeMemoryUtils.readCString((MemorySegment) AdapterBindings.gguf_get_tensor_name.invoke(gguf, i));
                if ((int) AdapterBindings.gguf_get_tensor_type.invoke(gguf, i) != GGML_TYPE_F32) {
                    throw new IOException("Unexpected type of the tensor " + name + " in " + path);
                }
                long size = (long) AdapterBindings.gguf_get_tensor_size.invoke(gguf, i);
                long offset = start + (long) AdapterBindings.gguf_get_tensor_offset.invoke(gguf, i);
                if (offset + size > file.size()) throw new EOFException("The file is incomplete: " + path);
                ByteBuffer buffer = ByteBuffer.allocate(Math.toIntExact(size)).order(ByteOrder.LITTLE_ENDIAN);
                while (buffer.hasRemaining()) {
                    if (file.read(buffer, offset + buffer.position()) < 0) throw new EOFException("The file is incomplete: " + path);
                }
                float[] values = new float[buffer.capacity() / Float.BYTES];
                buffer.flip().asFloatBuffer().get(values);
                tensors.put(name, values);
            }
            return Optional.of(tensors);
        } catch (IOException | RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to read " + path, t);
        } finally {
            if (gguf != null && gguf.address() != 0) {
                try {
                    AdapterBindings.gguf_free.invoke(gguf);
                } catch (Throwable ignored) { }
            }
        }
    }
}
