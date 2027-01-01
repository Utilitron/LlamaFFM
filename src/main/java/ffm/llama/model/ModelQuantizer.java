package ffm.llama.model;

import ffm.llama.binding.FileBindings;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.QuantizeConfig;
import ffm.llama.enums.ModelFileType;
import ffm.llama.enums.TensorType;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.BooleanSupplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Makes smaller versions of model files.
 */
public final class ModelQuantizer {
    
    static {
        LlamaBindings.init();
    }
    
    private ModelQuantizer() {}
    
    public static void quantize(Path input, Path output, ModelFileType fileType) {
        quantize(input, output, QuantizeConfig.of(fileType));
    }
    
    /**
     * Quantize a model file. This can take minutes and uses all CPU cores by default.
     *
     * @param input  The model, best in F16 or BF16. For a split model, the first file
     * @param output The file to write, which must not exist yet
     */
    public static void quantize(Path input, Path output, QuantizeConfig config) {
        boolean existed = true;
        try (Arena arena = Arena.ofConfined()) {
            if (!Files.isRegularFile(input)) throw new NoSuchFileException(input.toString());
            if (!config.isDryRun()) {
                // Writing over the input would destroy it
                Path first = config.isKeepSplit() ? firstSplit(input, output) : output;
                if (Files.exists(first)) throw new FileAlreadyExistsException(first.toString());
                existed = false;
            }
            MemorySegment params = params(arena, config);
            int result = (int) FileBindings.llama_model_quantize.invoke(arena.allocateFrom(input.toString()), arena.allocateFrom(output.toString()), params);
            if (result != 0) {
                throw new RuntimeException("Failed to quantize " + input + ". LlamaBindings.enableLogging() shows the reason");
            }
            existed = true;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to quantize " + input, t);
        } finally {
            // Do not leave half a model behind
            if (!existed && !config.isKeepSplit()) {
                try {
                    Files.deleteIfExists(output);
                } catch (IOException ignored) { }
            }
        }
    }
    
    private static Path firstSplit(Path input, Path output) {
        String name = input.getFileName().toString();
        Matcher count = Pattern.compile("-00001-of-(\\d{5})\\.gguf$").matcher(name);
        return Path.of(LlamaModel.splitPath(output.toString(), 1, count.find() ? Integer.parseInt(count.group(1)) : 1));
    }
    
    private static MemorySegment params(Arena arena, QuantizeConfig config) throws Throwable {
        MemorySegment params = FileBindings.newQuantizeParams(arena);
        set(params, "ftype", config.getFileType().getValue());
        set(params, "nthread", config.getThreads());
        set(params, "output_tensor_type", type(config.getOutputTensorType()));
        set(params, "token_embedding_type", type(config.getTokenEmbeddingType()));
        set(params, "allow_requantize", config.isAllowRequantize());
        set(params, "quantize_output_tensor", config.isQuantizeOutputTensor());
        set(params, "only_copy", config.isCopyOnly());
        set(params, "pure", config.isPure());
        set(params, "keep_split", config.isKeepSplit());
        set(params, "dry_run", config.isDryRun());
        set(params, "max_buf_size", config.getMaxBufferBytes());
        set(params, "target_bpw", config.getTargetBitsPerWeight());
        set(params, "target_size", config.getTargetSizeBytes());
        if (config.getStateFile() != null) set(params, "state_file", arena.allocateFrom(config.getStateFile().toString()));
        
        // Each list ends with an empty element
        if (config.getImportanceMatrix() != null) {
            set(params, "imatrix", matrix(arena, config.getImportanceMatrix().values()));
            Map<String, float[]> activations = config.getImportanceMatrix().activations();
            if (!activations.isEmpty() && FileBindings.hasQuantizeField("activations")) set(params, "activations", matrix(arena, activations));
        }
        if (!config.getMetadataOverrides().isEmpty()) {
            set(params, "kv_overrides", LlamaModel.metadataOverrides(config.getMetadataOverrides(), arena));
        }
        if (!config.getTensorTypes().isEmpty()) {
            MemorySegment list = arena.allocate(FileBindings.TENSOR_OVERRIDE_LAYOUT, config.getTensorTypes().size() + 1);
            long offset = 0;
            for (Map.Entry<String, TensorType> entry : config.getTensorTypes().entrySet()) {
                list.set(ValueLayout.ADDRESS, offset, arena.allocateFrom(entry.getKey()));
                list.set(ValueLayout.JAVA_INT, offset + 8, type(entry.getValue()));
                offset += FileBindings.TENSOR_OVERRIDE_LAYOUT.byteSize();
            }
            set(params, "tt_overrides", list);
        }
        if (!config.getPruneLayers().isEmpty()) {
            set(params, "prune_layers", endedBy(arena, config.getPruneLayers(), -1));
        }
        if (!config.getExcludedTypes().isEmpty()) {
            List<Integer> types = new ArrayList<>();
            for (TensorType type : config.getExcludedTypes()) types.add(type(type));
            set(params, "target_exclude", endedBy(arena, types, FileBindings.NO_TYPE));
        }
        if (config.getAbortCheck() != null) {
            MethodHandle check = MethodHandles.lookup().findStatic(ModelQuantizer.class, "shouldAbort",
                    MethodType.methodType(boolean.class, BooleanSupplier.class, MemorySegment.class)).bindTo(config.getAbortCheck());
            set(params, "abort_callback", Linker.nativeLinker().upcallStub(check,
                    FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS), arena));
        }
        return params;
    }
    
    private static void set(MemorySegment params, String field, Object value) {
        if (value != null) FileBindings.setQuantizeField(params, field, value);
    }
    
    private static Integer type(TensorType type) throws Throwable {
        if (type == null) return null;
        if (!FileBindings.hasTensorType(type.getValue())) {
            throw new UnsupportedOperationException("The loaded llama.cpp build does not support the tensor type " + type);
        }
        return type.getValue();
    }
    
    private static MemorySegment endedBy(Arena arena, List<Integer> values, int end) {
        MemorySegment list = arena.allocate(ValueLayout.JAVA_INT, values.size() + 1);
        for (int i = 0; i < values.size(); i++) list.setAtIndex(ValueLayout.JAVA_INT, i, values.get(i));
        list.setAtIndex(ValueLayout.JAVA_INT, values.size(), end);
        return list;
    }
    
    private static MemorySegment matrix(Arena arena, Map<String, float[]> values) {
        MemorySegment list = arena.allocate(FileBindings.IMATRIX_DATA_LAYOUT, values.size() + 1);
        long offset = 0;
        for (Map.Entry<String, float[]> entry : values.entrySet()) {
            list.set(ValueLayout.ADDRESS, offset, arena.allocateFrom(entry.getKey()));
            list.set(ValueLayout.ADDRESS, offset + 8, arena.allocateFrom(ValueLayout.JAVA_FLOAT, entry.getValue()));
            list.set(ValueLayout.JAVA_LONG, offset + 16, entry.getValue().length);
            offset += FileBindings.IMATRIX_DATA_LAYOUT.byteSize();
        }
        return list;
    }
    
    /** An exception must not reach native code, where it ends the program */
    private static boolean shouldAbort(BooleanSupplier check, MemorySegment data) {
        try {
            return check.getAsBoolean();
        } catch (Throwable t) {
            return true;
        }
    }
}
