package ffm.llama.binding;

import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.MemorySegment;

/**
 * What the loaded llama.cpp library is and supports
 *
 * @param systemInfo           CPU and backend features, as one line of text
 * @param gpuOffload           Whether layers can be placed on a GPU
 * @param rpc                  Whether layers can be placed on other machines
 * @param maxDevices           Most devices a model can be split across
 * @param maxParallelSequences Most sequences one context can hold
 */
public record LibraryInfo(
        String version,
        String systemInfo,
        boolean mmap,
        boolean mlock,
        boolean gpuOffload,
        boolean rpc,
        long maxDevices,
        long maxParallelSequences
) {
    public static LibraryInfo read() {
        LlamaBindings.init();
        try {
            return new LibraryInfo(
                    NativeMemoryUtils.readCString((MemorySegment) LlamaBindings.llama_version.invoke()),
                    NativeMemoryUtils.readCString((MemorySegment) LlamaBindings.llama_print_system_info.invoke()),
                    (boolean) LlamaBindings.llama_supports_mmap.invoke(),
                    (boolean) LlamaBindings.llama_supports_mlock.invoke(),
                    (boolean) LlamaBindings.llama_supports_gpu_offload.invoke(),
                    (boolean) LlamaBindings.llama_supports_rpc.invoke(),
                    (long) LlamaBindings.llama_max_devices.invoke(),
                    (long) LlamaBindings.llama_max_parallel_sequences.invoke());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read library information", t);
        }
    }
}
