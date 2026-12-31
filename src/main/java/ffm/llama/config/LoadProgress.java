package ffm.llama.config;

/**
 * Follows the loading of a model
 */
@FunctionalInterface
public interface LoadProgress {
    /**
     * @param progress From 0.0 to 1.0
     * @return false to stop loading
     */
    boolean update(float progress);
}
