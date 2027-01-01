package ffm.llama.training;

import java.util.function.Predicate;

/**
 * Settings for {@link ModelTrainer}. The defaults are those of llama.cpp's {@code llama-finetune}.
 */
public final class TrainingConfig {
    
    private final int contextSize;
    private final int stride;
    private final int epochs;
    private final Optimizer optimizer;
    private final float learningRate;
    private final float minLearningRate;
    private final float decayEpochs;
    private final float weightDecay;
    private final double validationShare;
    private final int threads;
    private final Predicate<String> trainedTensors;
    private final TrainingProgress progress;
    
    private TrainingConfig(Builder builder) {
        this.contextSize = builder.contextSize;
        this.stride = builder.stride > 0 ? builder.stride : builder.contextSize / 2;
        this.epochs = builder.epochs;
        this.optimizer = builder.optimizer;
        this.learningRate = builder.learningRate;
        this.minLearningRate = builder.minLearningRate;
        this.decayEpochs = builder.decayEpochs;
        this.weightDecay = builder.weightDecay;
        this.validationShare = builder.validationShare;
        this.threads = builder.threads;
        this.trainedTensors = builder.trainedTensors;
        this.progress = builder.progress;
    }
    
    public static Builder builder() {
        return new Builder();
    }
    
    public int getContextSize() { return contextSize; }
    public int getStride() { return stride; }
    public int getEpochs() { return epochs; }
    public Optimizer getOptimizer() { return optimizer; }
    public float getLearningRate() { return learningRate; }
    public float getMinLearningRate() { return minLearningRate; }
    public float getDecayEpochs() { return decayEpochs; }
    public float getWeightDecay() { return weightDecay; }
    public double getValidationShare() { return validationShare; }
    public int getThreads() { return threads; }
    public Predicate<String> getTrainedTensors() { return trainedTensors; }
    public TrainingProgress getProgress() { return progress; }
    
    /**
     * The learning rate of an epoch. With a minimum, it halves every {@code decayEpochs / log2(learningRate / minimum)}
     * epochs, and is the minimum from {@code decayEpochs} on, as in llama.cpp.
     */
    public float learningRate(int epoch) {
        if (minLearningRate <= 0) return learningRate;
        // As lr_opt in llama.cpp's common.cpp
        float decay = decayEpochs > 0 && decayEpochs < epochs ? decayEpochs : epochs;
        if (epoch >= decay) return minLearningRate;
        if (minLearningRate >= learningRate) return learningRate;
        double halvings = Math.log(learningRate / minLearningRate) / Math.log(2);
        return (float) (learningRate * Math.pow(0.5, epoch * halvings / decay));
    }
    
    public static final class Builder {
        private int contextSize = 256;
        private int stride;
        private int epochs = 2;
        private Optimizer optimizer = Optimizer.ADAMW;
        private float learningRate = 1e-5f;
        private float minLearningRate = -1;
        private float decayEpochs = -1;
        private float weightDecay = 0;
        private double validationShare = 0.05;
        private int threads = Runtime.getRuntime().availableProcessors();
        private Predicate<String> trainedTensors;
        private TrainingProgress progress;
        
        private Builder() {}
        
        /**
         * Tokens in each piece of text that the model learns from. llama.cpp rounds contexts up to a multiple of 256,
         * so only multiples of 256 are accepted. Memory use grows with it.
         */
        public Builder contextSize(int tokens) {
            if (tokens < 256 || tokens % 256 != 0) throw new IllegalArgumentException("contextSize must be a multiple of 256");
            this.contextSize = tokens;
            return this;
        }
        
        /** Tokens from the start of one piece to the start of the next. By default half the context, so pieces overlap */
        public Builder stride(int tokens) {
            if (tokens < 1) throw new IllegalArgumentException("stride must be at least 1");
            this.stride = tokens;
            return this;
        }
        
        /** How often to go over the whole text */
        public Builder epochs(int epochs) {
            if (epochs < 1) throw new IllegalArgumentException("epochs must be at least 1");
            this.epochs = epochs;
            return this;
        }
        
        public Builder optimizer(Optimizer optimizer) {
            if (optimizer == null) throw new IllegalArgumentException("optimizer is null");
            this.optimizer = optimizer;
            return this;
        }
        
        /** Learning rate of the first epoch */
        public Builder learningRate(float rate) {
            if (!(rate > 0) || !Float.isFinite(rate)) throw new IllegalArgumentException("learningRate must be above 0");
            this.learningRate = rate;
            return this;
        }
        
        /**
         * Lower the learning rate to {@code minimum} over {@code epochs} epochs, or over all epochs if there are fewer
         */
        public Builder learningRateDecay(float minimum, float epochs) {
            if (!(minimum > 0) || !(epochs > 0)) throw new IllegalArgumentException("The minimum and the epochs must be above 0");
            this.minLearningRate = minimum;
            this.decayEpochs = epochs;
            return this;
        }
        
        /** Share of each weight taken away in each step, from 0 to 1 */
        public Builder weightDecay(float decay) {
            if (!(decay >= 0 && decay <= 1)) throw new IllegalArgumentException("weightDecay must be from 0 to 1");
            this.weightDecay = decay;
            return this;
        }
        
        /** Share of the pieces, at the end of the text, that are only measured and not learned from. From 0 to below 1 */
        public Builder validationShare(double share) {
            if (!(share >= 0 && share < 1)) throw new IllegalArgumentException("validationShare must be from 0 to below 1");
            this.validationShare = share;
            return this;
        }
        
        public Builder threads(int threads) {
            if (threads < 1) throw new IllegalArgumentException("threads must be at least 1");
            this.threads = threads;
            return this;
        }
        
        /**
         * Train only the tensors whose names pass, such as {@code name -> name.startsWith("output")}. By default all
         * that llama.cpp can train: the 32-bit float ones, except the token embeddings.
         */
        public Builder trainedTensors(Predicate<String> filter) {
            this.trainedTensors = filter;
            return this;
        }
        
        public Builder progress(TrainingProgress progress) {
            this.progress = progress;
            return this;
        }
        
        public TrainingConfig build() {
            return new TrainingConfig(this);
        }
    }
}
