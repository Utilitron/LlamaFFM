package ffm.llama.enums;

/**
 * How to place threads on a machine with several memory nodes, such as a server with two CPUs (ggml_numa_strategy).
 */
public enum NumaStrategy {
    /** Spread the threads evenly over all nodes */
    DISTRIBUTE(1),
    /** Only use the node that the program started on */
    ISOLATE(2),
    /** Follow the CPU map given by the {@code numactl} command */
    NUMACTL(3);
    
    private final int value;
    
    NumaStrategy(int value) {this.value = value;}
    
    public int getValue() {return value;}
}
