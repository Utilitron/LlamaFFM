package ffm.llama.batch;

import ffm.llama.binding.BatchBindings;
import ffm.llama.binding.LlamaBindings;
import ffm.llama.utils.NativeCalls;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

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
            throw NativeCalls.failure("Failed to decode batch", t);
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
            throw NativeCalls.failure("Failed to free batch", t);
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
            throw NativeCalls.failure("Failed to get logits", t);
        }
    }
    
    /**
     * Get logits for a specific token in the batch
     */
    public MemorySegment getLogitsIth(int i) {
        try {
            return (MemorySegment) LlamaBindings.llama_get_logits_ith.invoke(ctx, i);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get logits", t);
        }
    }
    
    /**
     * What the samplers on the GPU left of the choice for the next token
     * (see {@link ffm.llama.context.LlamaContext#setSampler}).
     *
     * @param token         The chosen token, or -1 if the last samplers run on the CPU
     * @param candidates    Token IDs that are left. Empty if it is still the whole vocabulary, in order
     * @param logits        Score of each candidate
     * @param probabilities Probability of each candidate. Empty if the samplers did not compute them
     */
    public record Sampled(int token, int[] candidates, float[] logits, float[] probabilities) {}
    
    /**
     * Get the result of sampling on the GPU for a token in the batch
     *
     * @param i token index (-1 for the last one)
     */
    public Sampled getSampled(int i) {
        try {
            return new Sampled((int) BatchBindings.llama_get_sampled_token_ith.invoke(ctx, i),
                    sampled(BatchBindings.llama_get_sampled_candidates_ith, BatchBindings.llama_get_sampled_candidates_count_ith, i).toArray(ValueLayout.JAVA_INT),
                    sampled(BatchBindings.llama_get_sampled_logits_ith, BatchBindings.llama_get_sampled_logits_count_ith, i).toArray(ValueLayout.JAVA_FLOAT),
                    sampled(BatchBindings.llama_get_sampled_probs_ith, BatchBindings.llama_get_sampled_probs_count_ith, i).toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get the sampling result", t);
        }
    }
    
    private MemorySegment sampled(MethodHandle values, MethodHandle count, int i) throws Throwable {
        int size = (int) count.invoke(ctx, i);
        MemorySegment data = (MemorySegment) values.invoke(ctx, i);
        return size == 0 || data.equals(MemorySegment.NULL) ? MemorySegment.NULL : data.reinterpret(4L * size);
    }
    
    /**
     * Get embeddings (when context is in embedding mode)
     */
    public MemorySegment getEmbeddings() {
        try {
            return (MemorySegment) LlamaBindings.llama_get_embeddings.invoke(ctx);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get embeddings", t);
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
            throw NativeCalls.failure("Failed to get embeddings", t);
        }
    }
    
    /**
     * Get embeddings for a specific sequence
     */
    public MemorySegment getEmbeddingsSeq(int seqId) {
          try {
            return (MemorySegment) LlamaBindings.llama_get_embeddings_seq.invoke(ctx, seqId);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get embeddings for sequence", t);
        }
    }
    
}