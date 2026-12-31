package ffm.llama.enums;

/**
 * When to read large tensors that a model uses only in parts, such as per-layer embeddings (llama_lazy_mode).
 * Reading on demand needs memory mapping.
 */
public enum LazyMode {
    /** Read everything while loading */
    OFF(0),
    /** On demand for tensors larger than 4 GiB */
    AUTO(1),
    /** On demand for every tensor that supports it */
    ON(2);
    
    private final int value;
    
    LazyMode(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
