package ffm.llama.model;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.enums.LazyMode;
import ffm.llama.enums.LoadMode;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.utils.ControlTokenGuard;
import ffm.llama.utils.NativeMemoryUtils;
import ffm.llama.utils.TemplateDetector;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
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

    // Model metadata (cached after loading)
    private final int nVocab;
    private final int nCtxTrain;
    private final int nEmbd;
    private final int nLayer;
    private final long nParams;
    private final long modelSizeBytes;
    private volatile ControlTokenGuard controlTokenGuard;
    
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
        this.modelPath = path;
        // Shared, so that the model can be closed from another thread, such as a shutdown hook
        this.modelArena = Arena.ofShared();
        
        try {
            // Allocate path string in model's arena
            MemorySegment cPath = modelArena.allocateFrom(path);
            
            // Create model parameters struct
            MemorySegment modelParams = modelArena.allocate(LlamaBindings.MODEL_PARAMS_LAYOUT);
            
            // Get default parameters from llama.cpp
            MemorySegment defaultParams = (MemorySegment) LlamaBindings.llama_model_default_params.invoke(modelArena);
            MemorySegment.copy(defaultParams, 0, modelParams, 0, LlamaBindings.MODEL_PARAMS_LAYOUT.byteSize());
            
            // Always ensure we have a config (use default if null)
            this.modelConfig = (modelConfig != null) ? modelConfig : ModelConfig.createDefault();
            
            applyModelConfigToModelParams(modelParams, this.modelConfig);
            
            // Load the model
            MemorySegment rawPtr = (MemorySegment) LlamaBindings.llama_model_load_from_file.invoke(cPath, modelParams);
            
            if (rawPtr.equals(MemorySegment.NULL)) {
                throw new RuntimeException("Failed to load model: " + path);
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
                this.modelSizeBytes = Files.size(Path.of(modelPath));
            } catch (Throwable t) {
                // Free the model that was already loaded
                try {
                    LlamaBindings.llama_model_free.invoke(modelPtr);
                } catch (Throwable ignored) { }
                throw new RuntimeException("Failed to load model", t);
            }

        } catch (Throwable t) {
            try { modelArena.close(); } catch (Exception ignored) {}
            if (t instanceof UnsupportedOperationException unsupported) throw unsupported;
            throw new RuntimeException("Failed to load model", t);
        }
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
                LlamaBindings.MODEL_KV_OVERRIDES.set(modelParams, 0L, metadataOverrides(config.getMetadataOverrides()));
            }
            if (config.getLoadProgress() != null) {
                LlamaBindings.MODEL_PROGRESS_CALLBACK.set(modelParams, 0L, LlamaBindings.progressCallback(config.getLoadProgress(), modelArena));
            }
            
            // Keep MoE experts in RAM
            String expertPattern = cpuExpertPattern(config);
            if (expertPattern != null) {
                // Zeroed, so the second element ends the list
                MemorySegment overrides = modelArena.allocate(LlamaBindings.TENSOR_BUFT_OVERRIDE_LAYOUT, 2);
                LlamaBindings.TENSOR_BUFT_OVERRIDE_PATTERN.set(overrides, 0L, modelArena.allocateFrom(expertPattern));
                LlamaBindings.TENSOR_BUFT_OVERRIDE_BUFT.set(overrides, 0L, LlamaBindings.cpuBufferType());
                LlamaBindings.MODEL_TENSOR_BUFT_OVERRIDES.set(modelParams, 0L, overrides);
            }
            
        } catch (UnsupportedOperationException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to apply model config to model params", t);
        }
    }
    
    private MemorySegment metadataOverrides(Map<String, Object> overrides) {
        // Zeroed, so the empty key of the last element ends the list
        MemorySegment list = modelArena.allocate(LlamaBindings.KV_OVERRIDE_LAYOUT, overrides.size() + 1);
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
            throw new RuntimeException("Failed to read model metadata", t);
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
            throw new RuntimeException("Failed to read model metadata: " + key, t);
        }
    }
    
    private interface StringReader {
        /** @return length of the whole text without the terminating NUL, or negative if there is none */
        int read(MemorySegment buffer, long size) throws Throwable;
    }
    
    private static String readString(StringReader reader) throws Throwable {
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
            throw new RuntimeException("Failed to read model architecture", t);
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
            throw new RuntimeException("Failed to read special tokens", t);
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
            throw new RuntimeException("Failed to check for a control token", t);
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
            throw new RuntimeException("Failed to get token score", t);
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
            throw new RuntimeException("Failed to get BOS token", t);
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
            throw new RuntimeException("Failed to get EOS token", t);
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
            throw new RuntimeException("Failed to get EOT token", t);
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
            throw new RuntimeException("Failed to check for end of generation", t);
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
            throw new RuntimeException("Failed to get newline token", t);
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
            
            // Convert the native C-string to a Java String
            return NativeMemoryUtils.readCString(templatePtr);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to retrieve chat template", t);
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
            throw new RuntimeException("Failed to tokenize: " + text, t);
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
            throw new RuntimeException("Failed to read control tokens", t);
        }
        return tokens;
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
            throw new RuntimeException("Failed to read classifier labels", t);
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
            throw new RuntimeException("Failed to convert token to bytes: " + tokenId, t);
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
            throw new RuntimeException("Failed to detokenize", t);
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