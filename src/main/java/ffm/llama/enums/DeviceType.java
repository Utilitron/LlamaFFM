package ffm.llama.enums;

/**
 * Kind of a device that llama.cpp can compute on (ggml_backend_dev_type).
 */
public enum DeviceType {
    CPU,
    /** A GPU with its own memory. Devices of another machine count as this, too */
    GPU,
    /** A GPU that shares the memory of the CPU */
    INTEGRATED_GPU,
    /** Helps the CPU, for example a math library */
    ACCELERATOR,
    /** Several devices that act as one */
    META,
    /** A kind that this version of LlamaFFM does not know */
    UNKNOWN;
    
    public static DeviceType fromValue(int value) {
        return value >= 0 && value < UNKNOWN.ordinal() ? values()[value] : UNKNOWN;
    }
}
