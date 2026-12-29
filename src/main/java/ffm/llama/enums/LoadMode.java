package ffm.llama.enums;

/**
 * Model loading modes (llama_load_mode)
 */
public enum LoadMode {
    AUTO(-1),
    NONE(0),
    MMAP(1),
    MLOCK(2),
    MMAP_MLOCK(3),
    DIRECT_IO(4);
    
    private final int value;
    
    LoadMode(int value) {this.value = value;}
    
    /**
     * Combine the separate mmap and mlock settings into the mode llama.cpp expects
     */
    public static LoadMode of(boolean useMmap, boolean useMlock) {
        if (useMmap) return useMlock ? MMAP_MLOCK : MMAP;
        return useMlock ? MLOCK : NONE;
    }
    
    public int getValue() {return value;}
}
