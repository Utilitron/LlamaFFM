package ffm.llama.model;

import ffm.llama.binding.AdapterBindings;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Collections;
import java.util.Map;
import java.util.TreeMap;

/**
 * A LoRA adapter, which changes a model's behavior without replacing its weights. It belongs to the model that
 * loaded it with {@link LlamaModel#loadLoraAdapter}, and is freed together with that model.
 */
public final class LoraAdapter {
    
    private final LlamaModel model;
    private final MemorySegment ptr;
    private final String path;
    private final Map<String, String> metadata;
    private final int[] invocationTokens;
    
    LoraAdapter(LlamaModel model, MemorySegment ptr, String path) throws Throwable {
        this.model = model;
        this.ptr = ptr;
        this.path = path;
        
        Map<String, String> metadata = new TreeMap<>();
        int count = (int) AdapterBindings.llama_adapter_meta_count.invoke(ptr);
        for (int i = 0; i < count; i++) {
            int index = i;
            metadata.put(
                    LlamaModel.readString((buffer, size) -> (int) AdapterBindings.llama_adapter_meta_key_by_index.invoke(ptr, index, buffer, size)),
                    LlamaModel.readString((buffer, size) -> (int) AdapterBindings.llama_adapter_meta_val_str_by_index.invoke(ptr, index, buffer, size)));
        }
        this.metadata = Collections.unmodifiableMap(metadata);
        
        long tokens = (long) AdapterBindings.llama_adapter_get_alora_n_invocation_tokens.invoke(ptr);
        this.invocationTokens = tokens == 0 ? new int[0]
                : ((MemorySegment) AdapterBindings.llama_adapter_get_alora_invocation_tokens.invoke(ptr))
                .reinterpret(4 * tokens).toArray(ValueLayout.JAVA_INT);
    }
    
    /** The model that this adapter belongs to */
    public LlamaModel getModel() {
        return model;
    }
    
    public String getPath() {
        return path;
    }
    
    /** Settings of the adapter file as text, such as {@code adapter.lora.alpha} */
    public Map<String, String> getMetadata() {
        return metadata;
    }
    
    /**
     * For an activated LoRA (aLoRA): the tokens after which the adapter should be switched on. Empty for others.
     */
    public int[] getInvocationTokens() {
        return invocationTokens.clone();
    }
    
    public MemorySegment ptr() {
        model.ptr();    // Throws if the model is closed, which frees the adapter
        return ptr;
    }
    
    @Override
    public String toString() {
        return "LoraAdapter[" + path + "]";
    }
}
