package ffm.llama.model;

import ffm.llama.binding.BackendBindings;
import ffm.llama.enums.DeviceType;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;

/**
 * A device that llama.cpp can compute on, such as a GPU.
 *
 * @param name        Name to use in {@code ModelConfig}, such as {@code CUDA0} or {@code Vulkan0}
 * @param description Name of the hardware
 * @param freeMemory  Free memory in bytes when the list was made
 * @param totalMemory Memory in bytes
 */
public record ComputeDevice(String name, String description, DeviceType type, long freeMemory, long totalMemory) {
    
    /**
     * List the devices that the loaded library can use.
     */
    public static List<ComputeDevice> list() {
        List<ComputeDevice> devices = new ArrayList<>();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment memory = arena.allocate(ValueLayout.JAVA_LONG, 2);
            for (MemorySegment device : handles()) {
                BackendBindings.ggml_backend_dev_memory.invoke(device, memory, memory.asSlice(8));
                devices.add(new ComputeDevice(nameOf(device),
                        NativeMemoryUtils.readCString((MemorySegment) BackendBindings.ggml_backend_dev_description.invoke(device)),
                        typeOf(device),
                        memory.getAtIndex(ValueLayout.JAVA_LONG, 0), memory.getAtIndex(ValueLayout.JAVA_LONG, 1)));
            }
            return List.copyOf(devices);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to list devices", t);
        }
    }
    
    /**
     * Add the devices of another machine that runs llama.cpp's {@code rpc-server}. They then appear in
     * {@link #list}, and models loaded afterwards use them unless {@code devices} is set. The connection is
     * neither encrypted nor protected by a password, so only use it in a network you trust.
     *
     * @param endpoint Address and port, such as {@code 192.168.1.20:50052}
     */
    public static void addRemote(String endpoint) {
        if (!BackendBindings.addRpcServer(endpoint)) throw new IllegalStateException("No RPC server answers at " + endpoint);
    }
    
    /** Get the native device with this name */
    static MemorySegment handle(String name) {
        try {
            for (MemorySegment device : handles()) {
                if (nameOf(device).equalsIgnoreCase(name)) return device;
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to find device " + name, t);
        }
        throw new IllegalArgumentException("Unknown device " + name + ". Available: " + list().stream().map(ComputeDevice::name).toList());
    }
    
    static DeviceType typeOf(MemorySegment device) throws Throwable {
        return DeviceType.fromValue((int) BackendBindings.ggml_backend_dev_type.invoke(device));
    }
    
    private static String nameOf(MemorySegment device) throws Throwable {
        return NativeMemoryUtils.readCString((MemorySegment) BackendBindings.ggml_backend_dev_name.invoke(device));
    }
    
    private static List<MemorySegment> handles() throws Throwable {
        List<MemorySegment> handles = new ArrayList<>();
        long count = (long) BackendBindings.ggml_backend_dev_count.invoke();
        for (long i = 0; i < count; i++) handles.add((MemorySegment) BackendBindings.ggml_backend_dev_get.invoke(i));
        return handles;
    }
}
