package ffm.llama.config;

import ffm.llama.enums.ModelFileType;
import ffm.llama.enums.TensorType;
import ffm.llama.model.ImportanceMatrix;

import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.BooleanSupplier;

/**
 * Settings for {@link ffm.llama.model.ModelQuantizer}. Settings that are null are left to llama.cpp.
 */
public final class QuantizeConfig {
    
    private final ModelFileType fileType;
    private final Integer threads;
    private final TensorType outputTensorType;
    private final TensorType tokenEmbeddingType;
    private final boolean allowRequantize;
    private final boolean quantizeOutputTensor;
    private final boolean copyOnly;
    private final boolean pure;
    private final boolean keepSplit;
    private final boolean dryRun;
    private final ImportanceMatrix importanceMatrix;
    private final Map<String, Object> metadataOverrides;
    private final Map<String, TensorType> tensorTypes;
    private final List<Integer> pruneLayers;
    private final Float targetBitsPerWeight;
    private final Long targetSizeBytes;
    private final List<TensorType> excludedTypes;
    private final Path stateFile;
    private final Long maxBufferBytes;
    private final BooleanSupplier abortCheck;
    
    private QuantizeConfig(Builder builder) {
        this.fileType = builder.fileType;
        this.threads = builder.threads;
        this.outputTensorType = builder.outputTensorType;
        this.tokenEmbeddingType = builder.tokenEmbeddingType;
        this.allowRequantize = builder.allowRequantize;
        this.quantizeOutputTensor = builder.quantizeOutputTensor;
        this.copyOnly = builder.copyOnly;
        this.pure = builder.pure;
        this.keepSplit = builder.keepSplit;
        this.dryRun = builder.dryRun;
        this.importanceMatrix = builder.importanceMatrix;
        this.metadataOverrides = builder.metadataOverrides;
        this.tensorTypes = builder.tensorTypes;
        this.pruneLayers = builder.pruneLayers;
        this.targetBitsPerWeight = builder.targetBitsPerWeight;
        this.targetSizeBytes = builder.targetSizeBytes;
        this.excludedTypes = builder.excludedTypes;
        this.stateFile = builder.stateFile;
        this.maxBufferBytes = builder.maxBufferBytes;
        this.abortCheck = builder.abortCheck;
        
        if (targetBitsPerWeight != null && targetSizeBytes != null) {
            throw new IllegalArgumentException("Choose either targetBitsPerWeight or targetSizeBytes");
        }
        if ((targetBitsPerWeight != null || targetSizeBytes != null) && importanceMatrix == null) {
            throw new IllegalArgumentException("A target size needs an importance matrix");
        }
    }
    
    /** All tensors as the file type says, and everything else as llama.cpp's default */
    public static QuantizeConfig of(ModelFileType fileType) {
        return builder(fileType).build();
    }
    
    public static Builder builder(ModelFileType fileType) {
        return new Builder(fileType);
    }
    
    public ModelFileType getFileType() {return fileType;}
    public Integer getThreads() {return threads;}
    public TensorType getOutputTensorType() {return outputTensorType;}
    public TensorType getTokenEmbeddingType() {return tokenEmbeddingType;}
    public boolean isAllowRequantize() {return allowRequantize;}
    public boolean isQuantizeOutputTensor() {return quantizeOutputTensor;}
    public boolean isCopyOnly() {return copyOnly;}
    public boolean isPure() {return pure;}
    public boolean isKeepSplit() {return keepSplit;}
    public boolean isDryRun() {return dryRun;}
    public ImportanceMatrix getImportanceMatrix() {return importanceMatrix;}
    public Map<String, Object> getMetadataOverrides() {return metadataOverrides;}
    public Map<String, TensorType> getTensorTypes() {return tensorTypes;}
    public List<Integer> getPruneLayers() {return pruneLayers;}
    public Float getTargetBitsPerWeight() {return targetBitsPerWeight;}
    public Long getTargetSizeBytes() {return targetSizeBytes;}
    public List<TensorType> getExcludedTypes() {return excludedTypes;}
    public Path getStateFile() {return stateFile;}
    public Long getMaxBufferBytes() {return maxBufferBytes;}
    public BooleanSupplier getAbortCheck() {return abortCheck;}
    
    public static final class Builder {
        private final ModelFileType fileType;
        private Integer threads = null;
        private TensorType outputTensorType = null;
        private TensorType tokenEmbeddingType = null;
        private boolean allowRequantize = false;
        private boolean quantizeOutputTensor = true;
        private boolean copyOnly = false;
        private boolean pure = false;
        private boolean keepSplit = false;
        private boolean dryRun = false;
        private ImportanceMatrix importanceMatrix = null;
        private Map<String, Object> metadataOverrides = Map.of();
        private Map<String, TensorType> tensorTypes = Map.of();
        private List<Integer> pruneLayers = List.of();
        private Float targetBitsPerWeight = null;
        private Long targetSizeBytes = null;
        private List<TensorType> excludedTypes = List.of();
        private Path stateFile = null;
        private Long maxBufferBytes = null;
        private BooleanSupplier abortCheck = null;
        
        private Builder(ModelFileType fileType) {
            this.fileType = Objects.requireNonNull(fileType, "fileType");
        }
        
        /** CPU threads to use. By default, as many as the computer has */
        public Builder threads(int threads) {
            if (!(threads > 0)) throw new IllegalArgumentException("threads must be greater than 0");
            this.threads = threads;
            return this;
        }
        
        /** Type of the output tensor, in place of what the file type uses */
        public Builder outputTensorType(TensorType outputTensorType) {
            this.outputTensorType = outputTensorType;
            return this;
        }
        
        /** Type of the token embeddings, in place of what the file type uses */
        public Builder tokenEmbeddingType(TensorType tokenEmbeddingType) {
            this.tokenEmbeddingType = tokenEmbeddingType;
            return this;
        }
        
        /** Allow a model that is already quantized as the source. Quality is worse than from the original */
        public Builder allowRequantize(boolean allowRequantize) {
            this.allowRequantize = allowRequantize;
            return this;
        }
        
        /** Whether to quantize the output tensor */
        public Builder quantizeOutputTensor(boolean quantizeOutputTensor) {
            this.quantizeOutputTensor = quantizeOutputTensor;
            return this;
        }
        
        /** Only copy the tensors, for example to change the metadata, or to join a split model */
        public Builder copyOnly(boolean copyOnly) {
            this.copyOnly = copyOnly;
            return this;
        }
        
        /** Use one type for all tensors instead of a mix */
        public Builder pure(boolean pure) {
            this.pure = pure;
            return this;
        }
        
        /** Write as many files as the source has. The output path is then the start of their names, see {@link ffm.llama.model.LlamaModel#splitPath} */
        public Builder keepSplit(boolean keepSplit) {
            this.keepSplit = keepSplit;
            return this;
        }
        
        /** Only work out the size and write nothing. {@code LlamaBindings.enableLogging()} shows the result */
        public Builder dryRun(boolean dryRun) {
            this.dryRun = dryRun;
            return this;
        }
        
        /** Tells which weights matter most. The smallest types need it */
        public Builder importanceMatrix(ImportanceMatrix importanceMatrix) {
            this.importanceMatrix = importanceMatrix;
            return this;
        }
        
        /** Metadata to change or add. Values are a Boolean, String, whole number or floating point number */
        public Builder metadataOverrides(Map<String, Object> metadataOverrides) {
            this.metadataOverrides = Collections.unmodifiableMap(new LinkedHashMap<>(metadataOverrides));
            return this;
        }
        
        /** Types for the tensors whose name contains a match of the regular expression. The first match counts */
        public Builder tensorTypes(Map<String, TensorType> tensorTypes) {
            this.tensorTypes = Collections.unmodifiableMap(new LinkedHashMap<>(tensorTypes));
            return this;
        }
        
        /** Layers to leave out, counted from 0 */
        public Builder pruneLayers(List<Integer> pruneLayers) {
            this.pruneLayers = List.copyOf(pruneLayers);
            return this;
        }
        
        /** Choose the type of each tensor so that the model gets this size. Needs an importance matrix */
        public Builder targetBitsPerWeight(float targetBitsPerWeight) {
            if (!(targetBitsPerWeight > 0)) throw new IllegalArgumentException("targetBitsPerWeight must be greater than 0");
            this.targetBitsPerWeight = targetBitsPerWeight;
            return this;
        }
        
        /** Choose the type of each tensor so that the file gets this size. Needs an importance matrix */
        public Builder targetSizeBytes(long targetSizeBytes) {
            if (!(targetSizeBytes > 0)) throw new IllegalArgumentException("targetSizeBytes must be greater than 0");
            this.targetSizeBytes = targetSizeBytes;
            return this;
        }
        
        /** Types not to choose for a target size */
        public Builder excludedTypes(List<TensorType> excludedTypes) {
            this.excludedTypes = List.copyOf(excludedTypes);
            return this;
        }
        
        /** Where to keep the measurements for a target size, to use them again for another size */
        public Builder stateFile(Path stateFile) {
            this.stateFile = stateFile;
            return this;
        }
        
        /** Most memory for tensor data at once. By default 8 GiB */
        public Builder maxBufferBytes(long maxBufferBytes) {
            if (!(maxBufferBytes > 0)) throw new IllegalArgumentException("maxBufferBytes must be greater than 0");
            this.maxBufferBytes = maxBufferBytes;
            return this;
        }
        
        /** Called before each tensor. Returns true to stop */
        public Builder abortCheck(BooleanSupplier abortCheck) {
            this.abortCheck = abortCheck;
            return this;
        }
        
        public QuantizeConfig build() {
            return new QuantizeConfig(this);
        }
    }
}
