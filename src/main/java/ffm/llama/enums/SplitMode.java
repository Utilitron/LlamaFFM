package ffm.llama.enums;

/**
 * How to divide a model between several GPUs (llama_split_mode).
 */
public enum SplitMode {
    /** Use one GPU, see {@code mainGpu} */
    NONE(0),
    /** Place whole layers on each GPU, with their part of the KV cache. The default of llama.cpp */
    LAYER(1),
    /** Like {@link #LAYER}, but divide the rows of large tensors. Loading fails if the backend cannot do that */
    ROW(2),
    /** Divide every tensor, so that all GPUs work at the same time. Needs flash attention, and not every model architecture supports it */
    TENSOR(3);
    
    private final int value;
    
    SplitMode(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
