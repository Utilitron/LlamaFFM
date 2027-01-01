package ffm.llama.cache;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.config.ModelConfig;
import ffm.llama.model.LlamaModel;
import ffm.llama.utils.NativeCalls;

import java.lang.foreign.MemorySegment;

/**
 * Manages the KV cache for a {@link LlamaContext}.
 * All methods require the native context pointer and a valid memory handle.
 */
public class KvCacheManager {
    
    private final MemorySegment ctx;
    private final LlamaModel model;
    
    public KvCacheManager(MemorySegment ctx, LlamaModel model) {
        this.ctx = ctx;
        this.model = model;
    }
    
    /**
     * Obtains a handle to the internal KV cache memory.
     * May return NULL if the context hasn't been used yet or the memory
     * subsystem isn't fully initialised.
     */
    private MemorySegment getMemoryHandle() {
        try {
            if (ctx == null || ctx.equals(MemorySegment.NULL)) {
                return MemorySegment.NULL;
            }
            return (MemorySegment) LlamaBindings.llama_get_memory.invoke(ctx);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to obtain KV cache memory handle", t);
        }
    }
    
    /**
     * Clear the entire KV cache
     * Use when starting a fresh conversation
     */
    public void clearKvCache() {
        if (this.ctx == null || this.ctx.equals(MemorySegment.NULL)) {
            // Log or silently return if the context isn't active
            return;
        }
        try {
            MemorySegment memHandle = getMemoryHandle();
            
            if (memHandle.equals(MemorySegment.NULL)) {
                return;
            }
            
            // 'false' resets metadata (standard reset)
            // 'true' wipes the physical buffers.
            LlamaBindings.llama_memory_clear.invoke(memHandle, false);
            
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to clear KV cache", t);
        }
    }
    
    /**
     * Shifts the context window left by discarding the oldest tokens,
     * keeping the most recent `keepTokens` tokens.
     *
     * @param keepTokens Number of tokens to retain at the end of the sequence
     * @return The number of tokens removed, or 0 if no shift was needed
     */
    public int shiftContextLeft(int keepTokens) {
        int currentTokens = getMaxSequencePosition(0) + 1;
        
        if (currentTokens <= keepTokens) {
            return 0;
        }
        
        int tokensToRemove = currentTokens - keepTokens;
        discardTokens(0, tokensToRemove);
        return tokensToRemove;
    }
    
    /**
     * Discard a range of tokens and move the ones after it back to close the gap
     *
     * @param start First position to discard
     * @param count Number of tokens to discard
     * @throws IllegalStateException if this model does not support it, see {@link #canShift()}
     */
    public void discardTokens(int start, int count) {
        // llama.cpp aborts the process when asked to shift a cache that cannot be shifted
        if (!canShift()) {
            throw new IllegalStateException("This model does not support discarding tokens from its context");
        }
        int end = getMaxSequencePosition(0) + 1;
        
        // The end position is exclusive
        removeKvCacheTokens(0, start, start + count);
        shiftKvCacheSequence(0, start + count, end, -count);
    }
    
    /**
     * Whether the positions in this cache can be shifted
     */
    public boolean canShift() {
        try {
            return (boolean) LlamaBindings.llama_memory_can_shift.invoke(getMemoryHandle());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to check whether the KV cache can shift", t);
        }
    }
    
    /**
     * Remove tokens from a specific sequence in the KV cache
     *
     * @param seqId    Sequence ID (0 for single conversation)
     * @param posStart Start position (inclusive)
     * @param posEnd   End position (exclusive, -1 for all)
     * @return true if successful
     */
    public boolean removeKvCacheTokens(int seqId, int posStart, int posEnd) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                return false; // context not yet initialized
            }
            return (boolean) LlamaBindings.llama_memory_seq_rm.invoke(memHandle, seqId, posStart, posEnd);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to remove KV cache tokens", t);
        }
    }
    
    /**
     * Copy KV cache from one sequence to another
     * Useful for branching conversations or speculative decoding
     */
    public void copyKvCacheSequence(int seqIdSrc, int seqIdDst, int posStart, int posEnd) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("Cannot copy KV cache: context not yet initialized");
            }
            LlamaBindings.llama_memory_seq_cp.invoke(memHandle, seqIdSrc, seqIdDst, posStart, posEnd);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to copy KV cache sequence", t);
        }
    }
    
    /**
     * Keep only a specific sequence in the KV cache, removing all others
     */
    public void keepOnlySequence(int seqId) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("Cannot keep sequence: context not yet initialized");
            }
            LlamaBindings.llama_memory_seq_keep.invoke(memHandle, seqId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to keep sequence", t);
        }
    }
    
    /**
     * Add an offset to all positions in a sequence
     * Used for context shifting
     */
    public void shiftKvCacheSequence(int seqId, int posStart, int posEnd, int delta) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("Cannot shift KV cache: context not yet initialized");
            }
            LlamaBindings.llama_memory_seq_add.invoke(memHandle, seqId, posStart, posEnd, delta);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to shift KV cache sequence", t);
        }
    }
    
    /**
     * Divide all positions in a sequence by a divisor
     * Used for context compression
     */
    public void divideKvCacheSequence(int seqId, int posStart, int posEnd, int divisor) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("Cannot divide KV cache: context not yet initialized");
            }
            LlamaBindings.llama_memory_seq_div.invoke(memHandle, seqId, posStart, posEnd, divisor);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to divide KV cache sequence", t);
        }
    }
    
    /**
     * Get the first position that a sequence still holds. Above 0 after old tokens were discarded, for example by a
     * sliding attention window.
     * Returns -1 if sequence is empty
     */
    public int getMinSequencePosition(int seqId) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                return -1;   // context not yet used
            }
            return (int) LlamaBindings.llama_memory_seq_pos_min.invokeExact(memHandle, seqId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get min sequence position", t);
        }
    }
    
    /**
     * Get the maximum position in a sequence
     * Returns -1 if sequence is empty
     */
    public int getMaxSequencePosition(int seqId) {
        try {
            MemorySegment memHandle = getMemoryHandle();
            if (memHandle.equals(MemorySegment.NULL)) {
                return -1;   // context not yet used
            }
            return (int) LlamaBindings.llama_memory_seq_pos_max.invokeExact(memHandle, seqId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get max sequence position", t);
        }
    }
    
    /**
     * Estimate current KV cache usage in GB
     */
    public double estimateKvCacheUsageGB() {
        int maxPos = getMaxSequencePosition(0); // Default sequence
        if (maxPos < 0) {
            return 0.0;
        }
        
        return ModelConfig.estimateKvCacheSizeGB(
                maxPos + 1,
                model.getLayerCount(),
                model.getEmbeddingSize()
        );
    }
    
    /**
     * Print KV information to console
     */
    public void printInfo() {
        System.out.println("Max Seq Pos:     " + getMaxSequencePosition(0));
        System.out.println("Est. KV Cache:   " + String.format("%.2f GB", estimateKvCacheUsageGB()));
        System.out.println("=".repeat(60));
        System.out.println("\n\n");
    }
    
}