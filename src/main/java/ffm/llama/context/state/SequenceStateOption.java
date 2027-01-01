package ffm.llama.context.state;

/**
 * How to copy a sequence (llama_state_seq_flags).
 */
public enum SequenceStateOption {
    /**
     * Only copy what llama.cpp cannot roll back by itself: the sliding window, or the state of a recurrent model such
     * as Mamba. A small checkpoint to return to an earlier point of the same text. Other models have nothing to copy.
     */
    PARTIAL_ONLY(1),
    /**
     * Keep the data in the memory of the device, which is faster. The copy then only works in the same context, and
     * the next one of the same sequence replaces it.
     */
    ON_DEVICE(2);
    
    private final int value;
    
    SequenceStateOption(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
