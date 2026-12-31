package ffm.llama.enums;

/**
 * Which tokens each token can see (llama_attention_type), for embeddings
 */
public enum AttentionType {
    /** As the model file says */
    UNSPECIFIED(-1),
    /** Only the tokens before it */
    CAUSAL(0),
    /** All tokens */
    NON_CAUSAL(1);
    
    private final int value;
    
    AttentionType(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
