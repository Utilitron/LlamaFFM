package ffm.llama.binding;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.util.Map;

/**
 * Checks that the parameter struct layouts in {@link LlamaBindings} match the loaded llama library.
 * <p>
 * llama.cpp passes these structs by value and changes them between builds without a version marker.
 * A mismatch makes the library read the wrong fields, which shows up as crashes or silently wrong
 * settings. This compares the library's own default values, and the struct size, with what the
 * layouts expect, so a mismatch fails at startup with a clear message instead.
 */
final class StructLayoutCheck {
    
    /** Larger than any version of the structs, so a bigger native struct cannot overflow the buffer. */
    private static final long PROBE_SIZE = 4096;
    private static final byte SENTINEL = (byte) 0xA5;
    
    private static final Map<String, Integer> MODEL_DEFAULTS = Map.of(
            "n_gpu_layers", -1,
            "split_mode", 1,
            "load_mode", -1,
            "lazy_mode", 1,
            "vocab_only", 0,
            "use_extra_bufts", 1,
            "no_host", 0,
            "load_mtp", 0
    );
    
    private static final Map<String, Integer> CONTEXT_DEFAULTS = Map.of(
            "n_ctx", 512,
            "n_batch", 2048,
            "pooling_type", -1,
            "flash_attn_type", -1,
            "type_k", 1,
            "type_v", 1,
            "embeddings", 0,
            "offload_kqv", 1,
            "op_offload", 1,
            "swa_full", 1
    );
    
    private StructLayoutCheck() {}
    
    static void verify(Linker linker, SymbolLookup lookup) throws Throwable {
        verify(linker, lookup, "llama_model_default_params", LlamaBindings.MODEL_PARAMS_LAYOUT, MODEL_DEFAULTS);
        verify(linker, lookup, "llama_context_default_params", LlamaBindings.CONTEXT_PARAMS_LAYOUT, CONTEXT_DEFAULTS);
    }
    
    private static void verify(Linker linker, SymbolLookup lookup, String function,
                               StructLayout layout, Map<String, Integer> expected) throws Throwable {
        MethodHandle defaults = linker.downcallHandle(
                lookup.find(function).orElseThrow(),
                FunctionDescriptor.of(layout)
        );
        
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment probe = arena.allocate(PROBE_SIZE, 16);
            probe.fill(SENTINEL);
            SegmentAllocator allocator = (size, alignment) -> probe;
            MemorySegment ignored = (MemorySegment) defaults.invoke(allocator);
            
            for (long i = layout.byteSize(); i < PROBE_SIZE; i++) {
                if (probe.get(ValueLayout.JAVA_BYTE, i) != SENTINEL) {
                    throw mismatch(layout, "the library's struct is larger than " + layout.byteSize() + " bytes");
                }
            }
            
            for (Map.Entry<String, Integer> entry : expected.entrySet()) {
                MemoryLayout.PathElement field = MemoryLayout.PathElement.groupElement(entry.getKey());
                long offset = layout.byteOffset(field);
                int actual = layout.select(field).byteSize() == 1
                        ? probe.get(ValueLayout.JAVA_BYTE, offset)
                        : probe.get(ValueLayout.JAVA_INT, offset);
                if (actual != entry.getValue()) {
                    throw mismatch(layout, "default " + entry.getKey() + " is " + actual + ", expected " + entry.getValue());
                }
            }
        }
    }
    
    private static IllegalStateException mismatch(StructLayout layout, String detail) {
        return new IllegalStateException(layout.name().orElse("struct") + " does not match the loaded llama library ("
                + detail + "). Use the llama.cpp build named in the README, or update the layout in LlamaBindings"
                + " from that build's include/llama.h.");
    }
}
