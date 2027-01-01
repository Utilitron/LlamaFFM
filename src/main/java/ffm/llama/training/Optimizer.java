package ffm.llama.training;

/**
 * How training changes the weights (ggml_opt_optimizer_type).
 */
public enum Optimizer {
    /** Adapts the step for each weight. Needs memory for two more copies of the trained weights */
    ADAMW(0),
    /** Plain gradient descent, which needs no extra memory but usually a larger learning rate */
    SGD(1);
    
    private final int value;
    
    Optimizer(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
