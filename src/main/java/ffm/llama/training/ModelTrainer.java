package ffm.llama.training;

import ffm.llama.binding.AdapterBindings;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.binding.TrainingBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.context.LlamaContext;
import ffm.llama.enums.KVCacheType;
import ffm.llama.enums.LoadMode;
import ffm.llama.enums.TensorType;
import ffm.llama.model.LlamaModel;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

/**
 * Trains the weights of a model on a text, so that it continues texts like it. llama.cpp marks this as experimental.
 * <p>
 * llama.cpp trains only tensors of 32-bit floats, and never the token embeddings. So load the model from an F32
 * file, which {@link ffm.llama.model.ModelQuantizer} can make with {@code ModelFileType.F32}, or make one with
 * {@link LlamaModel#withNewWeights}. Load it with {@code useMmap(false)}, so that its weights can be changed. The
 * weights, their gradients and, with AdamW, two more copies must fit in memory.
 * <p>
 * The model then has the new weights. Save them with {@link LlamaModel#save}.
 */
public final class ModelTrainer {
    
    private static final String NOT_TRAINED_1 = "token_embd.weight";
    private static final String NOT_TRAINED_2 = "rope_freqs.weight";
    
    static {
        LlamaBindings.init();
    }
    
    private ModelTrainer() {}
    
    /**
     * Train on a text, which is tokenized with the model's start token
     */
    public static List<EpochResult> train(LlamaModel model, String text, TrainingConfig config) {
        return train(model, model.tokenize(text, true, false), config);
    }
    
    /**
     * Train on tokens. They are cut into pieces of {@code contextSize} tokens, in which the model learns to predict
     * each next token. This can take a long time, and the calling thread waits for it.
     *
     * @return One result for each epoch
     * @throws IllegalArgumentException if the text is too short, or the model has nothing that can be trained
     * @throws IllegalStateException    if the model was loaded with mmap
     * @throws UnsupportedOperationException if the loaded llama.cpp build is older than b11320
     */
    public static List<EpochResult> train(LlamaModel model, int[] tokens, TrainingConfig config) {
        // Older builds stop the program while building the training graph. llama_process came with b11320
        if (!LlamaBindings.has("llama_process")) {
            throw new UnsupportedOperationException("Training needs llama.cpp b11320 or newer");
        }
        if (model.getLoadMode() != LoadMode.NONE) {
            throw new IllegalStateException("Load the model with useMmap(false) to train it, so that its weights can be changed");
        }
        int size = config.getContextSize();
        if (tokens.length < size + 1) {
            throw new IllegalArgumentException("Training needs at least contextSize + 1 = " + (size + 1) + " tokens, got " + tokens.length);
        }
        int vocab = model.getVocabSize();
        for (int token : tokens) {
            if (token < 0 || token >= vocab) throw new IllegalArgumentException("Invalid token " + token);
        }
        requireTrainable(model, config.getTrainedTensors());
        
        long pieces = (tokens.length - size - 1) / config.getStride() + 1;
        long trained = (long) Math.floor(pieces * (1 - config.getValidationShare()));
        if (trained < 1) throw new IllegalArgumentException("validationShare leaves no text to train on");
        
        // Gradients need 32-bit floats everywhere, and the whole piece in one physical batch
        ModelConfig contextConfig = ModelConfig.Builder.create()
                .contextSize(size).batchSize(size).physicalBatchSize(size)
                .cacheType(KVCacheType.F32).flashAttention(false).autoFlashAttention(false)
                .cpuThreads(config.getThreads()).batchThreads(config.getThreads())
                .build();
        
        MemorySegment dataset = MemorySegment.NULL;
        MemorySegment trainResult = MemorySegment.NULL;
        MemorySegment evalResult = MemorySegment.NULL;
        try (Arena arena = Arena.ofConfined();
             LlamaContext context = new LlamaContext(model, contextConfig)) {
            dataset = TrainingBindings.newDataset(size, pieces);
            MemorySegment inputs = TrainingBindings.inputs(dataset, pieces * size);
            MemorySegment labels = TrainingBindings.labels(dataset, pieces * size);
            for (long piece = 0; piece < pieces; piece++) {
                int start = Math.toIntExact(piece * config.getStride());
                MemorySegment.copy(tokens, start, inputs, ValueLayout.JAVA_INT, piece * size * 4, size);
                MemorySegment.copy(tokens, start + 1, labels, ValueLayout.JAVA_INT, piece * size * 4, size);
            }
            
            // ggml_opt_optimizer_params, which llama.cpp reads before each step
            MemorySegment optimizer = arena.allocate(TrainingBindings.OPTIMIZER_PARAMS_LAYOUT);
            optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 0.9f);
            optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 0.999f);
            optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 3, 1e-8f);
            optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 4, config.getWeightDecay());
            optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 6, config.getWeightDecay());
            setLearningRate(optimizer, config.learningRate(0));
            
            MemorySegment params = arena.allocate(TrainingBindings.OPT_PARAMS_LAYOUT);
            params.set(ValueLayout.JAVA_INT, offset("n_ctx_train"), size);
            params.set(ValueLayout.ADDRESS, offset("param_filter"), filter(config.getTrainedTensors(), arena));
            params.set(ValueLayout.ADDRESS, offset("get_opt_pars"), TrainingBindings.CONSTANT_OPTIMIZER_PARAMS);
            params.set(ValueLayout.ADDRESS, offset("get_opt_pars_ud"), optimizer);
            params.set(ValueLayout.JAVA_INT, offset("optimizer_type"), config.getOptimizer().getValue());
            TrainingBindings.llama_opt_init.invoke(context.ptr(), model.ptr(), params);
            
            MemorySegment progress = config.getProgress() == null ? MemorySegment.NULL : progress(config.getProgress(), arena);
            trainResult = (MemorySegment) TrainingBindings.ggml_opt_result_init.invoke();
            evalResult = (MemorySegment) TrainingBindings.ggml_opt_result_init.invoke();
            List<EpochResult> results = new ArrayList<>();
            for (int epoch = 0; epoch < config.getEpochs(); epoch++) {
                float rate = config.learningRate(epoch);
                setLearningRate(optimizer, rate);
                TrainingBindings.llama_opt_epoch.invoke(context.ptr(), dataset, trainResult, evalResult, trained, progress, progress);
                boolean validated = trained < pieces;
                results.add(new EpochResult(epoch, rate, loss(trainResult), accuracy(trainResult),
                        validated ? loss(evalResult) : Double.NaN, validated ? accuracy(evalResult) : Double.NaN));
                TrainingBindings.ggml_opt_result_reset.invoke(trainResult);
                TrainingBindings.ggml_opt_result_reset.invoke(evalResult);
            }
            return results;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Training failed", t);
        } finally {
            try {
                if (trainResult.address() != 0) TrainingBindings.ggml_opt_result_free.invoke(trainResult);
                if (evalResult.address() != 0) TrainingBindings.ggml_opt_result_free.invoke(evalResult);
                if (dataset.address() != 0) TrainingBindings.ggml_opt_dataset_free.invoke(dataset);
            } catch (Throwable ignored) { }
        }
    }
    
    /** llama.cpp stops the program when there is nothing to train, so check first */
    private static void requireTrainable(LlamaModel model, Predicate<String> filter) {
        Map<String, TensorType> types = model.getTensorTypes();
        if (types.isEmpty()) return;
        for (Map.Entry<String, TensorType> tensor : types.entrySet()) {
            String name = tensor.getKey();
            if (tensor.getValue() == TensorType.F32 && !name.equals(NOT_TRAINED_1) && !name.equals(NOT_TRAINED_2)
                    && (filter == null || filter.test(name))) {
                return;
            }
        }
        throw new IllegalArgumentException("The model has no tensor that llama.cpp can train. It trains only 32-bit float tensors, "
                + "so make an F32 copy of the model with ModelQuantizer and ModelFileType.F32");
    }
    
    private static long offset(String field) {
        return TrainingBindings.OPT_PARAMS_LAYOUT.byteOffset(MemoryLayout.PathElement.groupElement(field));
    }
    
    private static void setLearningRate(MemorySegment optimizer, float rate) {
        optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 0, rate);
        optimizer.setAtIndex(ValueLayout.JAVA_FLOAT, 5, rate);
    }
    
    private static double loss(MemorySegment result) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment value = arena.allocate(ValueLayout.JAVA_DOUBLE);
            TrainingBindings.ggml_opt_result_loss.invoke(result, value, MemorySegment.NULL);
            return value.get(ValueLayout.JAVA_DOUBLE, 0);
        }
    }
    
    private static double accuracy(MemorySegment result) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment value = arena.allocate(ValueLayout.JAVA_DOUBLE);
            TrainingBindings.ggml_opt_result_accuracy.invoke(result, value, MemorySegment.NULL);
            return value.get(ValueLayout.JAVA_DOUBLE, 0);
        }
    }
    
    private static MemorySegment filter(Predicate<String> filter, Arena arena) throws ReflectiveOperationException {
        if (filter == null) return TrainingBindings.FILTER_ALL;
        MethodHandle target = MethodHandles.lookup().findStatic(ModelTrainer.class, "isTrained",
                MethodType.methodType(boolean.class, Predicate.class, MemorySegment.class, MemorySegment.class)).bindTo(filter);
        return Linker.nativeLinker().upcallStub(target, FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.ADDRESS), arena);
    }
    
    /** An exception must not reach native code, where it ends the program */
    private static boolean isTrained(Predicate<String> filter, MemorySegment tensor, MemorySegment userData) {
        try {
            return filter.test(NativeMemoryUtils.readCString((MemorySegment) TrainingBindings.ggml_get_name.invoke(tensor)));
        } catch (Throwable t) {
            return false;
        }
    }
    
    private static MemorySegment progress(TrainingProgress progress, Arena arena) throws ReflectiveOperationException {
        MethodHandle target = MethodHandles.lookup().findStatic(ModelTrainer.class, "onProgress",
                MethodType.methodType(void.class, TrainingProgress.class, boolean.class, MemorySegment.class, MemorySegment.class,
                        MemorySegment.class, long.class, long.class, long.class)).bindTo(progress);
        return Linker.nativeLinker().upcallStub(target, FunctionDescriptor.ofVoid(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS,
                ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG), arena);
    }
    
    private static void onProgress(TrainingProgress progress, boolean training, MemorySegment optimizer, MemorySegment dataset,
                                   MemorySegment result, long batch, long batches, long startMicros) {
        try {
            progress.update(training, batch, batches, loss(result));
        } catch (Throwable ignored) { }
    }
}
