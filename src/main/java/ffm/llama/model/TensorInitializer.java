package ffm.llama.model;

import java.util.Random;

/**
 * Gives the starting values of a tensor, for {@link LlamaModel#withNewWeights}. Called once for each tensor.
 */
@FunctionalInterface
public interface TensorInitializer {
    
    /**
     * @param name  Name of the tensor, such as {@code blk.0.attn_q.weight}
     * @param shape Its dimensions, the fastest changing first
     * @return All its values, as many as the product of the dimensions
     */
    float[] values(String name, long[] shape);
    
    /**
     * Random values from a normal distribution, a usual start for training. Norm weights start at 1 and biases at 0.
     *
     * @param seed              Makes the values repeatable
     * @param standardDeviation Spread of the values, such as 0.02
     */
    static TensorInitializer normal(long seed, float standardDeviation) {
        Random random = new Random(seed);
        return (name, shape) -> {
            long count = 1;
            for (long size : shape) count *= size;
            float[] values = new float[Math.toIntExact(count)];
            if (name.endsWith(".bias")) return values;
            if (name.contains("norm")) {
                java.util.Arrays.fill(values, 1);
                return values;
            }
            for (int i = 0; i < values.length; i++) values[i] = (float) (random.nextGaussian() * standardDeviation);
            return values;
        };
    }
}
