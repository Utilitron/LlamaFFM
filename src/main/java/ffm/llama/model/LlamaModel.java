package ffm.llama.model;

import ffm.llama.binding.AdapterBindings;
import ffm.llama.binding.BackendBindings;
import ffm.llama.binding.FileBindings;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.enums.DeviceType;
import ffm.llama.enums.LazyMode;
import ffm.llama.enums.LoadMode;
import ffm.llama.enums.TensorType;
import ffm.llama.binding.TrainingBindings;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.utils.ControlTokenGuard;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;
import ffm.llama.utils.TemplateDetector;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Represents a loaded llama.cpp model configuration.
 * Manages the model lifecycle and provides introspection capabilities.
 */
public class LlamaModel implements AutoCloseable {
    
    private static final Pattern RERANK_FIELD = Pattern.compile("\\{query}|\\{document}");
    
    private final Arena modelArena;
    private final MemorySegment modelPtr;
    private final MemorySegment vocabPtr;
    private final String modelPath;
    private final ModelConfig modelConfig;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final Map<LoraAdapter, Float> configuredLoraAdapters = new LinkedHashMap<>();

    // Model metadata (cached after loading)
    private final int nVocab;
    private final int nCtxTrain;
    private final int nEmbd;
    private final int nLayer;
    private final long nParams;
    private final long modelSizeBytes;
    private volatile ControlTokenGuard controlTokenGuard;
    
    /** Only for a model that is part of a larger file. Lazy loading can read it later */
    private NativeFile file;
    
    /** Names of the tensors, for a model with new weights, which are all 32-bit floats */
    private final List<String> newTensors;
    private Throwable newWeightsError;
    
    /**
     * Load a model from disk with default configuration
     */
    public LlamaModel(String path) {
        this(path, null);
    }
    
    /**
     * Load a model with explicit model configuration
     *
     * @param path        Path to .gguf model file
     * @param modelConfig Model configuration (null = auto-detect and use defaults)
     */
    public LlamaModel(String path, ModelConfig modelConfig) {
        this(List.of(path), modelConfig);
    }
    
    /**
     * Load a model that is split into several files. Only needed when their names do not follow llama.cpp's
     * pattern, such as {@code name-00001-of-00003.gguf}: for those, the path of the first file is enough.
     *
     * @param paths       Paths to all parts, in order
     * @param modelConfig Model configuration (null = auto-detect and use defaults)
     */
    public LlamaModel(List<String> paths, ModelConfig modelConfig) {
        this(paths, 0, modelConfig);
    }
    
    /**
     * Load a model that is part of a larger file
     *
     * @param path        The file
     * @param offset      Where the GGUF data starts in it. To use mmap, the tensor data must be aligned to 32 bytes
     * @param modelConfig Model configuration (null = auto-detect and use defaults)
     */
    public static LlamaModel fromPartOfFile(Path path, long offset, ModelConfig modelConfig) {
        if (offset < 0) throw new IllegalArgumentException("Invalid offset: " + offset);
        return new LlamaModel(List.of(path.toString()), offset, modelConfig, null);
    }
    
    /**
     * Make a model with the architecture, settings and vocabulary of a model file, but with new weights, for example to
     * train it from scratch with {@link ffm.llama.training.ModelTrainer}. All tensors are 32-bit floats. The file's own
     * weights are not read, and it may even have none. It is kept in memory, whatever {@code loadMode} says.
     *
     * @param metadataFrom The model file whose metadata to use
     * @param weights      Gives the values of each tensor, see {@link TensorInitializer#normal}
     */
    public static LlamaModel withNewWeights(Path metadataFrom, TensorInitializer weights, ModelConfig modelConfig) {
        if (weights == null) throw new IllegalArgumentException("weights is null");
        return new LlamaModel(List.of(metadataFrom.toString()), 0, modelConfig, weights);
    }
    
    private LlamaModel(List<String> paths, long fileOffset, ModelConfig modelConfig) {
        this(paths, fileOffset, modelConfig, null);
    }
    
    private LlamaModel(List<String> paths, long fileOffset, ModelConfig modelConfig, TensorInitializer weights) {
        if (paths.isEmpty()) throw new IllegalArgumentException("No model file given");
        String path = paths.getFirst();
        this.modelPath = path;
        // Shared, so that the model can be closed from another thread, such as a shutdown hook
        this.modelArena = Arena.ofShared();
        
        try {
            // Create model parameters struct
            MemorySegment modelParams = modelArena.allocate(LlamaBindings.MODEL_PARAMS_LAYOUT);
            
            // Get default parameters from llama.cpp
            MemorySegment defaultParams = (MemorySegment) LlamaBindings.llama_model_default_params.invoke(modelArena);
            MemorySegment.copy(defaultParams, 0, modelParams, 0, LlamaBindings.MODEL_PARAMS_LAYOUT.byteSize());
            
            // Always ensure we have a config (use default if null)
            this.modelConfig = (modelConfig != null) ? modelConfig : ModelConfig.createDefault();
            
            applyModelConfigToModelParams(modelParams, this.modelConfig);
            
            // Load the model
            MemorySegment rawPtr;
            this.newTensors = weights == null ? null : new ArrayList<>();
            if (weights != null) {
                rawPtr = withNewWeights(path, weights, modelParams);
            } else if (fileOffset > 0) {
                file = NativeFile.open(path, fileOffset);
                rawPtr = (MemorySegment) FileBindings.llama_model_load_from_file_ptr.invoke(file.pointer(), modelParams);
            } else if (paths.size() == 1) {
                rawPtr = (MemorySegment) LlamaBindings.llama_model_load_from_file.invoke(modelArena.allocateFrom(path), modelParams);
            } else {
                MemorySegment cPaths = modelArena.allocate(ValueLayout.ADDRESS, paths.size());
                for (int i = 0; i < paths.size(); i++) {
                    cPaths.setAtIndex(ValueLayout.ADDRESS, i, modelArena.allocateFrom(paths.get(i)));
                }
                rawPtr = (MemorySegment) BackendBindings.llama_model_load_from_splits.invoke(cPaths, (long) paths.size(), modelParams);
            }
            
            if (newWeightsError != null) {
                if (!rawPtr.equals(MemorySegment.NULL)) LlamaBindings.llama_model_free.invoke(rawPtr);
                throw newWeightsError;
            }
            if (rawPtr.equals(MemorySegment.NULL)) {
                throw new RuntimeException(loadFailure(path));
            }
            
            this.modelPtr = NativeMemoryUtils.asOpaqueHandle(rawPtr);
            
            // Extract metadata; if anything fails, free the native model pointer
            try {
                // Extract the Vocab pointer immediately
                this.vocabPtr = (MemorySegment) LlamaBindings.llama_model_get_vocab.invoke(modelPtr);
                
                // Cache metadata - Note: nVocab now uses vocabPtr
                this.nVocab = (int) LlamaBindings.llama_vocab_n_tokens.invoke(vocabPtr);
                this.nCtxTrain = (int) LlamaBindings.llama_model_n_ctx_train.invoke(modelPtr);
                this.nEmbd = (int) LlamaBindings.llama_model_n_embd.invoke(modelPtr);
                this.nLayer = (int) LlamaBindings.llama_model_n_layer.invoke(modelPtr);
                this.nParams = (long) LlamaBindings.llama_model_n_params.invoke(modelPtr);
                long size = -fileOffset;
                for (String part : paths) size += Files.size(Path.of(part));
                this.modelSizeBytes = weights != null ? (long) LlamaBindings.llama_model_size.invoke(modelPtr) : size;
                
                for (Map.Entry<Path, Float> lora : this.modelConfig.getLoraAdapters().entrySet()) {
                    configuredLoraAdapters.put(loadLoraAdapter(lora.getKey()), lora.getValue());
                }
            } catch (Throwable t) {
                // Free the model that was already loaded
                try {
                    LlamaBindings.llama_model_free.invoke(modelPtr);
                } catch (Throwable ignored) { }
                throw new RuntimeException("Failed to load model", t);
            }

        } catch (Throwable t) {
            try { modelArena.close(); } catch (Exception ignored) {}
            if (file != null) file.close();
            if (t instanceof UnsupportedOperationException unsupported) throw unsupported;
            throw new RuntimeException("Failed to load model", t);
        }
    }
    
    private MemorySegment withNewWeights(String path, TensorInitializer weights, MemorySegment modelParams) throws Throwable {
        MemorySegment source = AdapterBindings.openGguf(path);
        if (source.address() == 0) throw new IllegalArgumentException("Not a GGUF file: " + path);
        MemorySegment metadata = MemorySegment.NULL;
        try (Arena arena = Arena.ofConfined()) {
            // Only the metadata, so that llama.cpp makes every tensor with the default type
            metadata = (MemorySegment) TrainingBindings.gguf_init_empty.invoke();
            TrainingBindings.gguf_set_kv.invoke(metadata, source);
            MethodHandle target = MethodHandles.lookup().bind(this, "setWeights",
                    MethodType.methodType(void.class, TensorInitializer.class, MemorySegment.class, MemorySegment.class)).bindTo(weights);
            MemorySegment callback = Linker.nativeLinker().upcallStub(target,
                    FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS), arena);
            return (MemorySegment) TrainingBindings.llama_model_init_from_user.invoke(metadata, callback, MemorySegment.NULL, modelParams);
        } finally {
            AdapterBindings.gguf_free.invoke(source);
            if (metadata.address() != 0) AdapterBindings.gguf_free.invoke(metadata);
        }
    }
    
    /** Called by llama.cpp for each tensor. An exception must not reach native code, where it ends the program */
    private void setWeights(TensorInitializer weights, MemorySegment tensor, MemorySegment userData) {
        if (newWeightsError != null) return;
        try {
            String name = NativeMemoryUtils.readCString((MemorySegment) TrainingBindings.ggml_get_name.invoke(tensor));
            long[] shape = TrainingBindings.shape(tensor);
            long count = 1;
            for (long size : shape) count *= size;
            if (TrainingBindings.byteSize(tensor) != count * Float.BYTES) throw new IllegalStateException("The tensor " + name + " is not of 32-bit floats");
            float[] values = weights.values(name, shape);
            if (values == null || values.length != count) {
                throw new IllegalArgumentException("The weights for " + name + " must have " + count + " values");
            }
            try (Arena arena = Arena.ofConfined()) {
                TrainingBindings.ggml_backend_tensor_set.invoke(tensor, arena.allocateFrom(ValueLayout.JAVA_FLOAT, values), 0L, count * Float.BYTES);
            }
            newTensors.add(name);
        } catch (Throwable t) {
            newWeightsError = t;
        }
    }
    
    /**
     * Get the type of each tensor, as the file has it
     *
     * @return by name. Empty for a model that is part of a larger file. A type that LlamaFFM does not know is null
     */
    public Map<String, TensorType> getTensorTypes() {
        ensureNotClosed();
        Map<String, TensorType> types = new LinkedHashMap<>();
        if (newTensors != null) {
            for (String name : newTensors) types.put(name, TensorType.F32);
            return types;
        }
        if (file != null) return types;
        MemorySegment gguf = MemorySegment.NULL;
        try {
            gguf = AdapterBindings.openGguf(modelPath);
            if (gguf.address() == 0) return types;
            long count = (long) AdapterBindings.gguf_get_n_tensors.invoke(gguf);
            for (long i = 0; i < count; i++) {
                String name = NativeMemoryUtils.readCString((MemorySegment) AdapterBindings.gguf_get_tensor_name.invoke(gguf, i));
                types.put(name, TensorType.fromValue((int) AdapterBindings.gguf_get_tensor_type.invoke(gguf, i)));
            }
            return types;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the tensors of " + modelPath, t);
        } finally {
            if (gguf.address() != 0) {
                try {
                    AdapterBindings.gguf_free.invoke(gguf);
                } catch (Throwable ignored) { }
            }
        }
    }
    
    /**
     * Get how the weights were loaded. Only {@link LoadMode#NONE} keeps them in memory that can be changed, as training needs
     */
    public LoadMode getLoadMode() {
        if (newTensors != null) return LoadMode.NONE;
        return modelConfig.getLoadMode() != null ? modelConfig.getLoadMode() : LoadMode.of(modelConfig.isUseMmap(), modelConfig.isUseMlock());
    }
    
    /**
     * Apply model configuration to model parameters struct
     */
    private void applyModelConfigToModelParams(MemorySegment modelParams, ModelConfig config) {
        try {
            // Set GPU layers (0 = CPU only, >0 = offload N layers to GPU)
            LlamaBindings.MODEL_N_GPU_LAYERS.set(modelParams, 0L, config.getGpuLayers());
            
            LoadMode loadMode = config.getLoadMode() != null
                    ? config.getLoadMode() : LoadMode.of(config.isUseMmap(), config.isUseMlock());
            
            // Set load mode: mmap (memory-mapped file I/O for SSD offloading) and mlock (prevent swapping)
            LlamaBindings.MODEL_LOAD_MODE.set(modelParams, 0L, loadMode.getValue());
            // Builds without lazy mode always read everything while loading, which is what OFF asks for
            boolean alreadyOff = config.getLazyMode() == LazyMode.OFF
                    && !LlamaBindings.hasField(LlamaBindings.MODEL_PARAMS_LAYOUT, "lazy_mode");
            if (config.getLazyMode() != LazyMode.AUTO && !alreadyOff) {
                LlamaBindings.MODEL_LAZY_MODE.set(modelParams, 0L, config.getLazyMode().getValue());
            }
            LlamaBindings.MODEL_CHECK_TENSORS.set(modelParams, 0L, (byte) (config.isCheckTensors() ? 1 : 0));
            LlamaBindings.MODEL_USE_EXTRA_BUFTS.set(modelParams, 0L, (byte) (config.isRepackWeights() ? 1 : 0));
            LlamaBindings.MODEL_NO_HOST.set(modelParams, 0L, (byte) (config.isHostBuffers() ? 0 : 1));
            if (!config.getMetadataOverrides().isEmpty()) {
                LlamaBindings.MODEL_KV_OVERRIDES.set(modelParams, 0L, metadataOverrides(config.getMetadataOverrides(), modelArena));
            }
            if (config.getLoadProgress() != null) {
                LlamaBindings.MODEL_PROGRESS_CALLBACK.set(modelParams, 0L, LlamaBindings.progressCallback(config.getLoadProgress(), modelArena));
            }
            
            applyDevices(modelParams, config);
            
            // Place chosen tensors, then keep MoE experts in RAM. The first match counts
            Map<String, String> placement = new LinkedHashMap<>(config.getTensorPlacement());
            String expertPattern = cpuExpertPattern(config);
            if (expertPattern != null) placement.putIfAbsent(expertPattern, "CPU");
            if (!placement.isEmpty()) {
                // Zeroed, so the last element ends the list
                long size = LlamaBindings.TENSOR_BUFT_OVERRIDE_LAYOUT.byteSize();
                MemorySegment overrides = modelArena.allocate(LlamaBindings.TENSOR_BUFT_OVERRIDE_LAYOUT, placement.size() + 1);
                long offset = 0;
                for (Map.Entry<String, String> entry : placement.entrySet()) {
                    LlamaBindings.TENSOR_BUFT_OVERRIDE_PATTERN.set(overrides, offset, modelArena.allocateFrom(entry.getKey()));
                    LlamaBindings.TENSOR_BUFT_OVERRIDE_BUFT.set(overrides, offset, bufferType(entry.getValue()));
                    offset += size;
                }
                LlamaBindings.MODEL_TENSOR_BUFT_OVERRIDES.set(modelParams, 0L, overrides);
            }
            
        } catch (UnsupportedOperationException | IllegalArgumentException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to apply model config to model params", t);
        }
    }
    
    private static MemorySegment bufferType(String device) throws Throwable {
        return device.equalsIgnoreCase("CPU") ? LlamaBindings.cpuBufferType()
                : (MemorySegment) BackendBindings.ggml_backend_dev_buffer_type.invoke(ComputeDevice.handle(device));
    }
    
    private void applyDevices(MemorySegment modelParams, ModelConfig config) throws Throwable {
        if (config.getDevices() != null) {
            // Zeroed, so the last element ends the list
            MemorySegment devices = modelArena.allocate(ValueLayout.ADDRESS, config.getDevices().size() + 1);
            int i = 0;
            for (String name : config.getDevices()) {
                MemorySegment device = ComputeDevice.handle(name);
                if (ComputeDevice.typeOf(device) == DeviceType.CPU) {
                    throw new IllegalArgumentException("devices only takes GPUs. Use gpuLayers or tensorPlacement to keep weights on the CPU");
                }
                devices.setAtIndex(ValueLayout.ADDRESS, i++, device);
            }
            BackendBindings.MODEL_DEVICES.set(modelParams, 0L, devices);
        }
        if (config.getSplitMode() != null) {
            BackendBindings.MODEL_SPLIT_MODE.set(modelParams, 0L, config.getSplitMode().getValue());
        }
        BackendBindings.MODEL_MAIN_GPU.set(modelParams, 0L, config.getMainGpu());
        List<Float> shares = config.getTensorSplit();
        if (!shares.isEmpty()) {
            // llama.cpp reads one share for each possible device
            int maxDevices = Math.toIntExact((long) LlamaBindings.llama_max_devices.invoke());
            if (shares.size() > maxDevices) throw new IllegalArgumentException("tensorSplit has more than " + maxDevices + " shares");
            MemorySegment split = modelArena.allocate(ValueLayout.JAVA_FLOAT, maxDevices);
            for (int i = 0; i < shares.size(); i++) split.setAtIndex(ValueLayout.JAVA_FLOAT, i, shares.get(i));
            BackendBindings.MODEL_TENSOR_SPLIT.set(modelParams, 0L, split);
        }
    }
    
    static MemorySegment metadataOverrides(Map<String, Object> overrides, Arena arena) {
        // Zeroed, so the empty key of the last element ends the list
        MemorySegment list = arena.allocate(LlamaBindings.KV_OVERRIDE_LAYOUT, overrides.size() + 1);
        long offset = 0;
        for (Map.Entry<String, Object> override : overrides.entrySet()) {
            MemorySegment entry = list.asSlice(offset, LlamaBindings.KV_OVERRIDE_LAYOUT);
            entry.setString(LlamaBindings.KV_OVERRIDE_KEY_OFFSET, override.getKey());
            long value = LlamaBindings.KV_OVERRIDE_VALUE_OFFSET;
            int tag = switch (override.getValue()) {
                case Boolean flag -> {
                    entry.set(ValueLayout.JAVA_BOOLEAN, value, flag);
                    yield 2;
                }
                case String text -> {
                    entry.setString(value, text);
                    yield 3;
                }
                case Number number when number instanceof Float || number instanceof Double -> {
                    entry.set(ValueLayout.JAVA_DOUBLE, value, number.doubleValue());
                    yield 1;
                }
                case Number number -> {
                    entry.set(ValueLayout.JAVA_LONG, value, number.longValue());
                    yield 0;
                }
                default -> throw new IllegalArgumentException("Invalid metadata value for " + override.getKey());
            };
            entry.set(ValueLayout.JAVA_INT, 0, tag);
            offset += LlamaBindings.KV_OVERRIDE_LAYOUT.byteSize();
        }
        return list;
    }
    
    /**
     * Get the regular expression for the names of the expert tensors to keep in RAM, or null for none
     */
    static String cpuExpertPattern(ModelConfig config) {
        // LLM_FFN_EXPS_REGEX in llama.cpp's common.h
        String experts = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
        if (config.isCpuMoe()) return experts;
        if (config.getCpuMoeLayers() == 0) return null;
        return IntStream.range(0, config.getCpuMoeLayers())
                .mapToObj(Integer::toString)
                .collect(Collectors.joining("|", "blk\\.(", ")" + experts));
    }
    
    /**
     * Get the native pointer to the model
     * Used internally for context creation
     */
    public MemorySegment ptr() {
        ensureNotClosed();
        return modelPtr;
    }
    
    /**
     * Load a LoRA adapter that was made for this model. Switch it on with {@code LlamaContext.setLoraAdapters}.
     * It stays in memory until the model is closed.
     */
    public LoraAdapter loadLoraAdapter(Path path) {
        ensureNotClosed();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment adapter = (MemorySegment) AdapterBindings.llama_adapter_lora_init.invoke(modelPtr, arena.allocateFrom(path.toString()));
            if (adapter.address() == 0) {
                throw new RuntimeException("Failed to load LoRA adapter: " + path + ". LlamaBindings.enableLogging() shows the reason");
            }
            return new LoraAdapter(this, adapter, path.toString());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load LoRA adapter: " + path, t);
        }
    }
    
    /**
     * Get the LoRA adapters that {@code ModelConfig.loraAdapters} named, with their strength
     */
    public Map<LoraAdapter, Float> getConfiguredLoraAdapters() {
        return Collections.unmodifiableMap(configuredLoraAdapters);
    }
    
    /**
     * Get model path
     */
    public String getPath() {
        return modelPath;
    }
    
    /**
     * Get model configuration used for this model
     */
    public ModelConfig getModelConfig() {
        return modelConfig;
    }
    
    /**
     * Get vocabulary size
     */
    public int getVocabSize() {
        ensureNotClosed();
        return nVocab;
    }
    
    public MemorySegment vocabPtr() {
        ensureNotClosed();
        return vocabPtr;
    }
    
    /**
     * Get training context size
     */
    public int getTrainContextSize() {
        ensureNotClosed();
        return nCtxTrain;
    }
    
    /**
     * Get embedding dimensions
     */
    public int getEmbeddingSize() {
        ensureNotClosed();
        return nEmbd;
    }
    
    /**
     * Get number of layers
     */
    public int getLayerCount() {
        ensureNotClosed();
        return nLayer;
    }
    
    /**
     * Get total parameter count
     */
    public long getParameterCount() {
        ensureNotClosed();
        return nParams;
    }
    
    /**
     * Get model size in bytes
     */
    public long getModelSizeBytes() {
        ensureNotClosed();
        return modelSizeBytes;
    }
    
    /**
     * Get model size in GB
     */
    public double getModelSizeGB() {
        ensureNotClosed();
        return modelSizeBytes / 1_000_000_000.0;
    }
    
    /**
     * Get a human-readable description of the model
     */
    public String getDescription() {
        ensureNotClosed();
        try (Arena tempArena = Arena.ofConfined()) {
            MemorySegment buffer = tempArena.allocate(256);
            int len = (int) LlamaBindings.llama_model_desc.invoke(modelPtr, buffer, 256L);
            if (len > 0) {
                return NativeMemoryUtils.readCStringExact(buffer, len);
            }
            return "Unknown";
        } catch (Throwable t) {
            return "Unknown";
        }
    }
    
    /**
     * Get the settings stored in the model file, as text. Lists, such as the vocabulary, are not included.
     */
    public Map<String, String> getMetadata() {
        ensureNotClosed();
        try {
            int count = (int) LlamaBindings.llama_model_meta_count.invoke(modelPtr);
            Map<String, String> metadata = new TreeMap<>();
            for (int i = 0; i < count; i++) {
                int index = i;
                metadata.put(
                        readString((buffer, size) -> (int) LlamaBindings.llama_model_meta_key_by_index.invoke(modelPtr, index, buffer, size)),
                        readString((buffer, size) -> (int) LlamaBindings.llama_model_meta_val_str_by_index.invoke(modelPtr, index, buffer, size)));
            }
            return metadata;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read model metadata", t);
        }
    }
    
    /**
     * Get one setting from the model file, such as {@code general.name}
     *
     * @return its value as text, or null if the file does not have it or it is a list
     */
    public String getMetadata(String key) {
        ensureNotClosed();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nativeKey = arena.allocateFrom(key);
            return readString((buffer, size) -> (int) LlamaBindings.llama_model_meta_val_str.invoke(modelPtr, nativeKey, buffer, size));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read model metadata: " + key, t);
        }
    }
    
    /**
     * Get a list of strings from the model file. llama.cpp reads only the lists that its speech templates use:
     * {@code tokenizer.tts_dicts} and {@code tokenizer.tts_dict.*}
     *
     * @return the strings, or null if the file has no such list or the llama.cpp build cannot read lists
     */
    public List<String> getMetadataList(String key) {
        ensureNotClosed();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nativeKey = arena.allocateFrom(key);
            int n = (int) LlamaBindings.llama_model_meta_arr_n.invokeExact(modelPtr, nativeKey);
            if (n < 0) return null;
            List<String> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                MemorySegment item = (MemorySegment) LlamaBindings.llama_model_meta_arr_str.invokeExact(modelPtr, nativeKey, i);
                out.add(item.equals(MemorySegment.NULL) ? "" : item.reinterpret(Long.MAX_VALUE).getString(0));
            }
            return out;
        } catch (UnsupportedOperationException e) {
            return null;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read model metadata: " + key, t);
        }
    }
    
    interface StringReader {
        /** @return length of the whole text without the terminating NUL, or negative if there is none */
        int read(MemorySegment buffer, long size) throws Throwable;
    }
    
    static String readString(StringReader reader) throws Throwable {
        long size = 256;
        while (true) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment buffer = arena.allocate(size);
                int length = reader.read(buffer, size);
                if (length < 0) return null;
                if (length < size) return new String(buffer.asSlice(0, length).toArray(ValueLayout.JAVA_BYTE), StandardCharsets.UTF_8);
                size = length + 1L;
            }
        }
    }
    
    /**
     * Start a sampler configuration from the settings the model file recommends. Without any, this is the same as
     * {@code SamplerConfig.builder()}.
     */
    public LlamaSampler.SamplerConfig.Builder recommendedSampling() {
        return recommendedSampling(getMetadata());
    }
    
    static LlamaSampler.SamplerConfig.Builder recommendedSampling(Map<String, String> metadata) {
        LlamaSampler.SamplerConfig.Builder config = LlamaSampler.SamplerConfig.builder();
        Float temperature = samplingValue(metadata, "temp");
        Float topK = samplingValue(metadata, "top_k");
        Float topP = samplingValue(metadata, "top_p");
        Float minP = samplingValue(metadata, "min_p");
        if (topK != null) config.topK(topK.intValue());
        if (topP != null) config.topP(topP);
        if (minP != null) config.minP(minP);
        
        Float xtcProbability = samplingValue(metadata, "xtc_probability");
        if (xtcProbability != null && xtcProbability > 0) {
            config.xtc(new LlamaSampler.Xtc(xtcProbability, or(samplingValue(metadata, "xtc_threshold"), 0.1f)));
        }
        Float repeat = samplingValue(metadata, "penalty_repeat");
        if (repeat != null && repeat != 1.0f) {
            config.penalties(new LlamaSampler.Penalties((int) or(samplingValue(metadata, "penalty_last_n"), 64), repeat, 0, 0));
        }
        float mirostat = or(samplingValue(metadata, "mirostat"), 0);
        if (mirostat > 0) {
            config.mirostat(new LlamaSampler.Mirostat((int) mirostat,
                    or(samplingValue(metadata, "mirostat_tau"), 5.0f), or(samplingValue(metadata, "mirostat_eta"), 0.1f)));
        }
        if (temperature != null) {
            // A temperature of 0 means the most likely token
            if (temperature <= 0 && mirostat <= 0) config.greedy(true);
            else config.temperature(temperature);
        }
        return config;
    }
    
    private static Float samplingValue(Map<String, String> metadata, String name) {
        String value = metadata.get("general.sampling." + name);
        try {
            return value == null ? null : Float.valueOf(value);
        } catch (NumberFormatException e) {
            return null;
        }
    }
    
    private static float or(Float value, float otherwise) {
        return value != null ? value : otherwise;
    }
    
    /**
     * Get what kind of model this is, and its dimensions
     */
    public ModelArchitecture getArchitecture() {
        ensureNotClosed();
        try {
            int fileType = (int) LlamaBindings.llama_model_ftype.invoke(modelPtr);
            return new ModelArchitecture(
                    getMetadata("general.architecture"),
                    NativeMemoryUtils.readCString((MemorySegment) LlamaBindings.llama_ftype_name.invoke(fileType)),
                    (boolean) LlamaBindings.llama_model_has_encoder.invoke(modelPtr),
                    (boolean) LlamaBindings.llama_model_has_decoder.invoke(modelPtr),
                    (boolean) LlamaBindings.llama_model_is_recurrent.invoke(modelPtr),
                    (boolean) LlamaBindings.llama_model_is_hybrid.invoke(modelPtr),
                    (boolean) LlamaBindings.llama_model_is_diffusion.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_decoder_start_token.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_n_embd_inp.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_n_embd_out.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_n_head.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_n_head_kv.invoke(modelPtr),
                    (int) LlamaBindings.llama_model_n_swa.invoke(modelPtr),
                    LlamaBindings.has("llama_model_n_layer_swa") ? (int) LlamaBindings.llama_model_n_layer_swa.invoke(modelPtr) : -1,
                    (int) LlamaBindings.llama_model_n_layer_nextn.invoke(modelPtr),
                    (float) LlamaBindings.llama_model_rope_freq_scale_train.invoke(modelPtr));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read model architecture", t);
        }
    }
    
    /**
     * Get the IDs of all special tokens, including those for fill-in-the-middle
     */
    public SpecialTokens getSpecialTokens() {
        ensureNotClosed();
        try {
            return new SpecialTokens(
                    getBosToken(), getEosToken(), getEotToken(),
                    vocabToken(LlamaBindings.llama_vocab_sep),
                    getNewlineToken(),
                    vocabToken(LlamaBindings.llama_vocab_pad),
                    vocabToken(LlamaBindings.llama_vocab_mask),
                    (boolean) LlamaBindings.llama_vocab_get_add_bos.invoke(vocabPtr),
                    (boolean) LlamaBindings.llama_vocab_get_add_eos.invoke(vocabPtr),
                    (boolean) LlamaBindings.llama_vocab_get_add_sep.invoke(vocabPtr),
                    vocabToken(LlamaBindings.llama_vocab_fim_pre),
                    vocabToken(LlamaBindings.llama_vocab_fim_suf),
                    vocabToken(LlamaBindings.llama_vocab_fim_mid),
                    vocabToken(LlamaBindings.llama_vocab_fim_pad),
                    vocabToken(LlamaBindings.llama_vocab_fim_rep),
                    vocabToken(LlamaBindings.llama_vocab_fim_sep));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read special tokens", t);
        }
    }
    
    private int vocabToken(MethodHandle getter) throws Throwable {
        return (int) getter.invoke(vocabPtr);
    }
    
    /**
     * Whether a token is a control token, which has no text of its own to show
     */
    public boolean isControlToken(int tokenId) {
        ensureNotClosed();
        requireValidToken(tokenId);
        try {
            return (boolean) LlamaBindings.llama_vocab_is_control.invoke(vocabPtr, tokenId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to check for a control token", t);
        }
    }
    
    /**
     * Get a token's attributes, the {@code LLAMA_TOKEN_ATTR_*} flags of {@code llama.h}, such as 8 for a control token
     * and 16 for a token the model's makers added
     */
    public int getTokenAttributes(int tokenId) {
        ensureNotClosed();
        requireValidToken(tokenId);
        try {
            return (int) LlamaBindings.llama_vocab_get_attr.invokeExact(vocabPtr, tokenId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read a token's attributes", t);
        }
    }
    
    /**
     * Get a token's text as the vocabulary stores it. Unlike {@link #tokenToString}, a space can show as {@code Ġ} or
     * {@code ▁}, the way the tokenizer writes it
     */
    public String getTokenText(int tokenId) {
        ensureNotClosed();
        requireValidToken(tokenId);
        try {
            MemorySegment text = (MemorySegment) LlamaBindings.llama_vocab_get_text.invokeExact(vocabPtr, tokenId);
            String value = NativeMemoryUtils.readCString(text);
            return value == null ? "" : value;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read a token's text", t);
        }
    }
    
    /**
     * Get the score the tokenizer gives a token
     */
    public float getTokenScore(int tokenId) {
        ensureNotClosed();
        requireValidToken(tokenId);
        try {
            return (float) LlamaBindings.llama_vocab_get_score.invoke(vocabPtr, tokenId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get token score", t);
        }
    }
    
    /**
     * Get BOS (Beginning of Sequence) token ID
     */
    public int getBosToken() {
        ensureNotClosed();
        try {
            return (int) LlamaBindings.llama_vocab_bos.invoke(vocabPtr);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get BOS token", t);
        }
    }
    
    /**
     * Get EOS (End of Sequence) token ID
     */
    public int getEosToken() {
        ensureNotClosed();
        try {
            return (int) LlamaBindings.llama_vocab_eos.invoke(vocabPtr);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get EOS token", t);
        }
    }
    
    /**
     * Get EOT (End of Turn) token ID
     */
    public int getEotToken() {
        ensureNotClosed();
        try {
            return (int) LlamaBindings.llama_vocab_eot.invoke(vocabPtr);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get EOT token", t);
        }
    }
    
    /**
     * Whether a token ends generation. A model can have more of these than its EOS and EOT tokens.
     */
    public boolean isEndOfGeneration(int tokenId) {
        ensureNotClosed();
        try {
            return (boolean) LlamaBindings.llama_vocab_is_eog.invoke(vocabPtr, tokenId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to check for end of generation", t);
        }
    }
    
    /**
     * Get newline token ID
     */
    public int getNewlineToken() {
        ensureNotClosed();
        try {
            return (int) LlamaBindings.llama_vocab_nl.invoke(vocabPtr);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get newline token", t);
        }
    }
    
    /**
     * Retrieves the GGUF chat template (e.g., Jinja2 format) from the model.
     * Returns null if no template is found.
     */
    public String getChatTemplate() {
        return getChatTemplate(null);
    }
    
    /**
     * Get a named template of the model file, such as {@code rerank}, or null if it has none with this name
     */
    public String getChatTemplate(String name) {
        ensureNotClosed();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment templatePtr = (MemorySegment) LlamaBindings.llama_model_chat_template.invoke(modelPtr,
                    name == null ? MemorySegment.NULL : arena.allocateFrom(name));
            
            if (templatePtr.equals(MemorySegment.NULL)) {
                return null;
            }
            
            // The model owns the text and ends it with a NUL; a speech template can be far longer than 64 KB
            return templatePtr.reinterpret(Long.MAX_VALUE).getString(0);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to retrieve chat template", t);
        }
    }
    
    /**
     * Tokenize a string into token IDs
     *
     * @param text    Text to tokenize
     * @param addBos  Whether to add BOS token
     * @param special Whether to parse special tokens
     * @return Array of token IDs
     */
    public int[] tokenize(String text, boolean addBos, boolean special) {
        ensureNotClosed();
        try (Arena tempArena = Arena.ofConfined()) {
            // Allocate C string
            MemorySegment textSeg = tempArena.allocateFrom(text);
            // llama_tokenize takes the length in UTF-8 bytes, without the terminating NUL
            int textLen = Math.toIntExact(textSeg.byteSize() - 1);
            
            // Estimate max tokens (generous buffer)
            int maxTokens = textLen + 256;
            MemorySegment tokenBuf = tempArena.allocate(ValueLayout.JAVA_INT, maxTokens);
            
            // Call llama_tokenize with text_len
            int nTokens = (int) LlamaBindings.llama_tokenize.invoke(
                    vocabPtr,
                    textSeg,
                    textLen,
                    tokenBuf,
                    maxTokens,
                    addBos,
                    special
            );
            
            if (nTokens < 0) {
                throw new RuntimeException("Tokenization failed with code: " + nTokens);
            }
            
            // Copy tokens to Java array
            int[] tokens = new int[nTokens];
            for (int i = 0; i < nTokens; i++) {
                tokens[i] = tokenBuf.getAtIndex(ValueLayout.JAVA_INT, i);
            }
            return tokens;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to tokenize: " + text, t);
        }
    }
    
    /**
     * Get the guard that keeps this model's control tokens in message text from being read as real ones
     */
    public ControlTokenGuard controlTokenGuard() {
        ensureNotClosed();
        if (controlTokenGuard == null) controlTokenGuard = new ControlTokenGuard(findControlTokens());
        return controlTokenGuard;
    }
    
    private List<String> findControlTokens() {
        // LLAMA_TOKEN_ATTR_UNKNOWN and LLAMA_TOKEN_ATTR_CONTROL: the tokens only parsed when "special" is set
        int parsedAsSpecial = 1 | 8;
        List<String> tokens = new ArrayList<>();
        try {
            for (int token = 0; token < nVocab; token++) {
                int attributes = (int) LlamaBindings.llama_vocab_get_attr.invokeExact(vocabPtr, token);
                if ((attributes & parsedAsSpecial) != 0) tokens.add(tokenToString(token));
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read control tokens", t);
        }
        return tokens;
    }
    
    /**
     * Write the model to a GGUF file, for example after training it. The model must be loaded with
     * {@code ModelConfig.repackWeights(false)}, because llama.cpp cannot read weights back that it rearranged for the CPU.
     *
     * @param path The file to write, which must not exist yet
     * @throws UnsupportedOperationException if llama.cpp cannot save this architecture
     */
    public void save(Path path) {
        ensureNotClosed();
        // It would end the program
        if (modelConfig.isRepackWeights()) throw new IllegalStateException("Load the model with repackWeights(false) to save it");
        String architecture = getMetadata("general.architecture");
        if (!FileBindings.canSave(architecture)) {
            throw new UnsupportedOperationException("The loaded llama.cpp build cannot save models of the architecture " + architecture);
        }
        // llama.cpp does not report errors, so find the likely ones first
        try (Arena arena = Arena.ofConfined()) {
            Files.createFile(path);
            FileBindings.llama_model_save_to_file.invoke(modelPtr, arena.allocateFrom(path.toString()));
            if (Files.size(path) == 0) {
                Files.delete(path);
                throw new IOException("Failed to write " + path);
            }
            // Training sets it to the size of the pieces it learned from
            if ((int) LlamaBindings.llama_model_n_ctx_train.invoke(modelPtr) != nCtxTrain) {
                setContextLength(path, architecture + ".context_length", nCtxTrain);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to save model", t);
        }
    }
    
    /** Why llama.cpp may have refused a model file, for the error */
    private static String loadFailure(String path) {
        String message = "Failed to load model: " + path + ".";
        String architecture = AdapterBindings.metadataString(path, "general.architecture");
        if (architecture != null) {
            message += " Its architecture is " + architecture + ", which the loaded llama.cpp may not know if it is older than the model.";
        }
        return message + " LlamaBindings.enableLogging() shows the reason";
    }
    
    /** Change a number in the metadata of a file, which keeps its size */
    private static void setContextLength(Path path, String key, int value) throws Throwable {
        MemorySegment gguf = AdapterBindings.openGguf(path.toString());
        if (gguf.address() == 0) return;
        try (Arena arena = Arena.ofConfined()) {
            long id = (long) TrainingBindings.gguf_find_key.invoke(gguf, arena.allocateFrom(key));
            // GGUF_TYPE_UINT32
            if (id < 0 || (int) TrainingBindings.gguf_get_kv_type.invoke(gguf, id) != 4) return;
            long size = (long) TrainingBindings.gguf_get_meta_size.invoke(gguf);
            TrainingBindings.gguf_set_val_u32.invoke(gguf, arena.allocateFrom(key), value);
            if ((long) TrainingBindings.gguf_get_meta_size.invoke(gguf) != size) return;
            MemorySegment meta = arena.allocate(size);
            TrainingBindings.gguf_get_meta_data.invoke(gguf, meta);
            try (java.nio.channels.FileChannel file = java.nio.channels.FileChannel.open(path, java.nio.file.StandardOpenOption.WRITE)) {
                java.nio.ByteBuffer buffer = meta.asByteBuffer();
                while (buffer.hasRemaining()) file.write(buffer, buffer.position());
            }
        } finally {
            AdapterBindings.gguf_free.invoke(gguf);
        }
    }
    
    /**
     * Get the name of one file of a split model, such as {@code model-00002-of-00004.gguf}
     *
     * @param prefix Path and start of the name
     * @param index  Number of the file, from 1
     * @param count  Number of files
     */
    public static String splitPath(String prefix, int index, int count) {
        if (index < 1 || index > count) throw new IllegalArgumentException("Invalid file " + index + " of " + count);
        return splitName(FileBindings.llama_split_path, prefix, index, count)
                .orElseThrow(() -> new IllegalArgumentException("Invalid split: " + prefix));
    }
    
    /**
     * Get the start of the name of a split model, the opposite of {@link #splitPath}
     *
     * @return empty if the path does not belong to this file number and count
     */
    public static Optional<String> splitPrefix(String path, int index, int count) {
        return splitName(FileBindings.llama_split_prefix, path, index, count);
    }
    
    private static Optional<String> splitName(MethodHandle function, String text, int index, int count) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment input = arena.allocateFrom(text);
            MemorySegment result = arena.allocate(input.byteSize() + 64);
            int length = (int) function.invoke(result, result.byteSize(), input, index - 1, count);
            return length > 0 ? Optional.of(result.getString(0)) : Optional.empty();
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the split name", t);
        }
    }
    
    /**
     * Whether the input goes through an encoder first, as in T5
     */
    public boolean hasEncoder() {
        ensureNotClosed();
        try {
            return (boolean) LlamaBindings.llama_model_has_encoder.invoke(modelPtr);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read model architecture", t);
        }
    }
    
    /**
     * The token that the output of an encoder model starts with
     */
    public int getDecoderStartToken() {
        ensureNotClosed();
        try {
            int token = (int) LlamaBindings.llama_model_decoder_start_token.invoke(modelPtr);
            return token >= 0 ? token : (int) LlamaBindings.llama_vocab_bos.invoke(vocabPtr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read decoder start token", t);
        }
    }
    
    /**
     * Tokenize a formatted prompt whose message text went through {@link #controlTokenGuard()}
     */
    public int[] tokenizeGuarded(String prompt) {
        return tokenizeGuarded(prompt, true);
    }
    
    private int[] tokenizeGuarded(String prompt, boolean addBos) {
        String[] parts = ControlTokenGuard.split(prompt);
        IntStream tokens = Arrays.stream(tokenize(parts[0], addBos, true));
        for (int i = 1; i < parts.length; i++) {
            tokens = IntStream.concat(tokens, Arrays.stream(tokenize(parts[i], false, true)));
        }
        return tokens.toArray();
    }
    
    /**
     * Put a search query and a document together the way a reranking model expects.
     */
    public int[] tokenizeRerank(String query, String document) {
        String template = getChatTemplate("rerank");
        if (template != null) {
            // In one pass, so that a query containing {document} stays as it is
            ControlTokenGuard guard = controlTokenGuard();
            Map<String, String> values = Map.of("{query}", guard.protect(query), "{document}", guard.protect(document));
            return tokenizeGuarded(RERANK_FIELD.matcher(template).replaceAll(match -> Matcher.quoteReplacement(values.get(match.group()))), false);
        }
        
        SpecialTokens special = getSpecialTokens();
        int end = special.eos() >= 0 ? special.eos() : special.separator();
        IntStream.Builder tokens = IntStream.builder();
        if (special.addBos()) tokens.add(special.bos());
        for (int token : tokenize(query, false, false)) tokens.add(token);
        if (special.addEos()) tokens.add(end);
        if (special.addSep()) tokens.add(special.separator());
        for (int token : tokenize(document, false, false)) tokens.add(token);
        if (special.addEos()) tokens.add(end);
        return tokens.build().toArray();
    }
    
    /**
     * Get the labels of a classification model, in the order of its scores. A label is empty if the file does not
     * name it. Other models have one output or none that counts.
     */
    public List<String> getClassifierLabels() {
        ensureNotClosed();
        try {
            int count = (int) LlamaBindings.llama_model_n_cls_out.invoke(modelPtr);
            List<String> labels = new ArrayList<>();
            for (int i = 0; i < count; i++) {
                MemorySegment label = (MemorySegment) LlamaBindings.llama_model_cls_label.invoke(modelPtr, i);
                labels.add(label.address() == 0 ? "" : NativeMemoryUtils.readCString(label));
            }
            return List.copyOf(labels);
        } catch (UnsupportedOperationException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read classifier labels", t);
        }
    }
    
    /**
     * Convert a single token ID to its string representation.
     * A token can hold only part of a character: to join tokens into text, decode {@link #tokenToBytes}
     * with a {@link ffm.llama.utils.Utf8StreamDecoder}, or use {@link #detokenize}.
     */
    public String tokenToString(int tokenId) {
        return new String(tokenToBytes(tokenId), StandardCharsets.UTF_8);
    }
    
    /**
     * Get the UTF-8 bytes of a single token
     */
    public byte[] tokenToBytes(int tokenId) {
        ensureNotClosed();
        requireValidToken(tokenId);
        try (Arena tempArena = Arena.ofConfined()) {
            // llama_token_to_piece signature:
            // int32_t llama_token_to_piece(vocab, token, buf, length, lstrip, special)
            int size = 256;
            while (true) {
                MemorySegment buffer = tempArena.allocate(size);
                int len = (int) LlamaBindings.llama_token_to_piece.invoke(
                        vocabPtr,
                        tokenId,
                        buffer,
                        size,    // buffer length
                        0,       // lstrip (chars to remove from left)
                        true     // special tokens
                );
                if (len >= 0) return buffer.asSlice(0, len).toArray(ValueLayout.JAVA_BYTE);
                
                // A negative result is the size the token needs
                if (-len <= size) return new byte[0];
                size = -len;
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to convert token to bytes: " + tokenId, t);
        }
    }
    
    /**
     * Detokenize an array of tokens to text
     */
    public String detokenize(int[] tokens, boolean special, boolean unparse) {
        ensureNotClosed();
        for (int token : tokens) requireValidToken(token);
        
        try (Arena tempArena = Arena.ofConfined()) {
            // Allocate token array
            MemorySegment tokenSeg = tempArena.allocate(ValueLayout.JAVA_INT, tokens.length);
            for (int i = 0; i < tokens.length; i++) {
                tokenSeg.setAtIndex(ValueLayout.JAVA_INT, i, tokens[i]);
            }
            
            int bufSize = tokens.length * 8 + 256;
            while (true) {
                MemorySegment textBuf = tempArena.allocate(bufSize);
                
                // Call llama_detokenize
                int len = (int) LlamaBindings.llama_detokenize.invoke(
                        vocabPtr,
                        tokenSeg,
                        tokens.length,
                        textBuf,
                        bufSize,
                        special,
                        unparse
                );
                if (len >= 0) return NativeMemoryUtils.readCStringExact(textBuf, len);
                
                // A negative result is the size the text needs
                if (-len <= bufSize) throw new RuntimeException("Detokenization failed with code: " + len);
                bufSize = -len;
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to detokenize", t);
        }
    }
    
    /**
     * Reject invalid token IDs before touching native code, which would end the JVM
     */
    private void requireValidToken(int token) {
        if (token < 0 || token >= nVocab) {
            throw new IllegalArgumentException("Invalid token ID: " + token);
        }
    }
    
    public void printInfo() {
        ensureNotClosed();
        System.out.println("=".repeat(60));
        System.out.println("Model Information");
        System.out.println("=".repeat(60));
        System.out.println("Model Name       " + Paths.get(modelPath).getFileName().toString());
        System.out.println("Model Template   " + TemplateDetector.detectTemplate(getChatTemplate()));
        System.out.println("Vocab Size:      " + String.format("%,d", nVocab));
        System.out.println("Embedding Dim:   " + nEmbd);
        System.out.println("Layers:          " + nLayer);
        System.out.println("Train Context:   " + String.format("%,d", nCtxTrain));
        System.out.println("BOS Token:       " + getBosToken());
        System.out.println("EOS Token:       " + getEosToken());
        System.out.println("=".repeat(60));
        System.out.println("\n\n");
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        
        try {
            if (modelPtr != null && !modelPtr.equals(MemorySegment.NULL)) {
                // Free the model
                LlamaBindings.llama_model_free.invoke(modelPtr);
            }
        } catch (Throwable t) {
            // Log but don't throw - we're in cleanup
            System.err.println("Warning: Failed to free model: " + t.getMessage());
        } finally {
            if (file != null) file.close();
            try { modelArena.close(); } catch (Exception ignored) {}
        }
    }
    
    /**
     * Checks if this model has been closed.
     *
     * @return true if close() has been called
     */
    public boolean isClosed() {
        return closed.get();
    }
    
    /**
     * Ensures this model is not closed.
     *
     * @throws IllegalStateException if model is closed
     */
    private void ensureNotClosed() {
        if (closed.get()) {
            throw new IllegalStateException("Model has been closed");
        }
    }
    
    @Override
    public String toString() {
        return "LlamaModel[path=" + modelPath + ", closed=" + closed.get() + "]";
    }
}