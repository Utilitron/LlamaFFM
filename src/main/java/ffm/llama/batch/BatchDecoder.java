package ffm.llama.batch;

import ffm.llama.binding.BatchBindings;
import ffm.llama.binding.LlamaBindings;
import java.lang.foreign.MemorySegment;

/**
 * Handles batch decoding and retrieval of logits / embeddings.
 */
public class BatchDecoder {
    
    private final MemorySegment ctx;
    private MemorySegment extendedBatch;
    
    public BatchDecoder(MemorySegment ctx) {
        this.ctx = ctx;
    }
    
    /**
     * Decode a batch of tokens
     *
     * @param batch The batch to decode
     * @return 0 on success, 1 if the context has no room, 2 if it was aborted
     *         (see {@link ffm.llama.context.LlamaContext#setAbortCheck}), negative on error
     * @throws IllegalArgumentException if the batch is larger than {@code ModelConfig.batchSize}
     */
    public int decode(LlamaBatch batch) {
        return process(BatchBindings.PROCESS_TYPE_DECODE, batch);
    }
    
    /**
     * Run the encoder of a model that has one, such as T5. Decoding then continues from its output.
     *
     * @param batch The whole input, because the encoder reads it in one go
     * @return 0 on success, negative on error
     * @throws IllegalArgumentException if the batch is larger than {@code ModelConfig.physicalBatchSize}
     */
    public int encode(LlamaBatch batch) {
        return process(BatchBindings.PROCESS_TYPE_ENCODE, batch);
    }
    
    private int process(int type, LlamaBatch batch) {
        if (this.ctx == null || this.ctx.equals(MemorySegment.NULL)) {
            throw new IllegalStateException("LlamaContext is not initialized or has been closed.");
        }
        
        try {
            boolean encode = type == BatchBindings.PROCESS_TYPE_ENCODE;
            // Older builds end the program when a batch is too large
            int limit = (int) (encode ? BatchBindings.llama_n_ubatch : BatchBindings.llama_n_batch).invoke(ctx);
            if (batch.size() > limit) {
                throw new IllegalArgumentException(String.format("The batch has %d tokens, but ModelConfig.%s is %d",
                        batch.size(), encode ? "physicalBatchSize" : "batchSize", limit));
            }
            if (!BatchBindings.EXTENDED) {
                return (int) (encode ? BatchBindings.llama_encode : LlamaBindings.llama_decode).invoke(ctx, batch.getSegment());
            }
            
            if (extendedBatch == null) extendedBatch = (MemorySegment) BatchBindings.llama_batch_ext_init.invoke(ctx);
            return batch.copyTo(extendedBatch) ? (int) BatchBindings.llama_process.invoke(ctx, type, extendedBatch) : -1;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to decode batch", t);
        }
    }
    
    /**
     * Free the batch memory. Called by the context before it closes.
     */
    public void close() {
        if (extendedBatch == null) return;
        try {
            BatchBindings.llama_batch_ext_free.invoke(extendedBatch);
            extendedBatch = null;
        } catch (Throwable t) {
            throw new RuntimeException("Failed to free batch", t);
        }
    }
    
    /**
     * Get logits for the last processed token
     * Returns a pointer to float array of size vocab_size
     */
    public MemorySegment getLogits() {
        try {
            return (MemorySegment) LlamaBindings.llama_get_logits.invoke(ctx);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get logits", t);
        }
    }
    
    /**
     * Get logits for a specific token in the batch
     */
    public MemorySegment getLogitsIth(int i) {
        try {
            return (MemorySegment) LlamaBindings.llama_get_logits_ith.invoke(ctx, i);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get logits", t);
        }
    }
    
    /**
     * Get embeddings (when context is in embedding mode)
     */
    public MemorySegment getEmbeddings() {
        try {
            return (MemorySegment) LlamaBindings.llama_get_embeddings.invoke(ctx);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get embeddings", t);
        }
    }
    
    /**
     * Get embeddings for a specific token in the batch.
     *
     * @param index token index (0‑based)
     */
    public MemorySegment getEmbeddingsIth(int index) {
            try {
            return (MemorySegment) LlamaBindings.llama_get_embeddings_ith.invoke(ctx, index);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get embeddings", t);
        }
    }
    
    /**
     * Get embeddings for a specific sequence
     */
    public MemorySegment getEmbeddingsSeq(int seqId) {
          try {
            return (MemorySegment) LlamaBindings.llama_get_embeddings_seq.invoke(ctx, seqId);
        } catch (Throwable t) {
            throw new RuntimeException("Failed to get embeddings for sequence", t);
        }
    }
    
}