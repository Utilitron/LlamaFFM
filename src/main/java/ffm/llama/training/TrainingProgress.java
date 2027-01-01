package ffm.llama.training;

/**
 * Called from a native thread after each physical batch. An exception in it is ignored.
 */
@FunctionalInterface
public interface TrainingProgress {
    
    /**
     * @param training True while training, false while measuring the validation part
     * @param batch    Batches done in this part of the epoch, from 1
     * @param batches  Batches in this part of the epoch
     * @param loss     Mean loss so far in this part of the epoch
     */
    void update(boolean training, long batch, long batches, double loss);
}
