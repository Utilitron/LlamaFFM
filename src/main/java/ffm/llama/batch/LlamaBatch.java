package ffm.llama.batch;

import ffm.llama.binding.BatchBindings;
import ffm.llama.binding.LlamaBindings;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Wrapper for llama_batch for efficient token processing
 * Supports both prefill (parallel) and decode (sequential) phases
 */
public class LlamaBatch implements AutoCloseable {
    
    private static final int MAX_POSITIONS = 4;
    
    private final MemorySegment batchSegment;
    private final int maxTokens;

    // Pointers to batch data
    private final MemorySegment tokenPtr;
    private final MemorySegment posPtr;
    private final MemorySegment nSeqIdPtr;
    private final MemorySegment seqIdPtr;
    private final MemorySegment logitsPtr;
    private final MemorySegment seqIds;
    private final int maxSequences;
    
    /** Entries given as an embedding instead of a token, with their positions */
    private final Map<Integer, Embedding> embeddings = new HashMap<>();
    
    record Embedding(float[] values, int[] positions) {}

    private int nTokens;

    private final Arena batchArena;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    /**
     * Create a new batch with specified capacity
     *
     * @param maxTokens Maximum number of tokens this batch can hold
     * @param maxSeqId  Maximum number of sequences that one token can belong to (1 for a single conversation)
     */
    public LlamaBatch(int maxTokens, int maxSeqId) {
        if (maxTokens <= 0) {
            throw new IllegalArgumentException("maxTokens must be positive, got " + maxTokens);
        }

        if (maxSeqId <= 0) {
            throw new IllegalArgumentException("maxSeqId must be positive, got " + maxSeqId);
        }

        this.maxTokens = maxTokens;
        this.nTokens = 0;
        this.batchArena = Arena.ofConfined();

        // The sequences of every entry, one after the other, and a list of pointers to them
        this.maxSequences = maxSeqId;
        this.tokenPtr = batchArena.allocate(ValueLayout.JAVA_INT, maxTokens);
        this.posPtr = batchArena.allocate(ValueLayout.JAVA_INT, maxTokens);
        this.nSeqIdPtr = batchArena.allocate(ValueLayout.JAVA_INT, maxTokens);
        this.seqIds = batchArena.allocate(ValueLayout.JAVA_INT, (long) maxTokens * maxSeqId);
        this.seqIdPtr = batchArena.allocate(ValueLayout.ADDRESS, maxTokens);
        for (int i = 0; i < maxTokens; i++) {
            seqIdPtr.setAtIndex(ValueLayout.ADDRESS, i, seqIds.asSlice((long) i * maxSeqId * Integer.BYTES));
        }
        this.logitsPtr = batchArena.allocate(ValueLayout.JAVA_BYTE, maxTokens);
        
        this.batchSegment = batchArena.allocate(LlamaBindings.BATCH_LAYOUT);
        LlamaBindings.BATCH_TOKEN.set(batchSegment, 0L, tokenPtr);
        LlamaBindings.BATCH_POS.set(batchSegment, 0L, posPtr);
        LlamaBindings.BATCH_N_SEQ_ID.set(batchSegment, 0L, nSeqIdPtr);
        LlamaBindings.BATCH_SEQ_ID.set(batchSegment, 0L, seqIdPtr);
        LlamaBindings.BATCH_LOGITS.set(batchSegment, 0L, logitsPtr);
    }
    
    /**
     * Create a new batch with specified capacity and a default single sequence.
     * Equivalent to {@code new LlamaBatch(maxTokens, 1)}.
     *
     * @param maxTokens Maximum number of tokens this batch can hold
     * @return New LlamaBatch instance
     */
    public static LlamaBatch create(int maxTokens) {
        return new LlamaBatch(maxTokens, 1);
    }
    
    /**
     * Create a batch for a single token (common for decode phase)
     */
    public static LlamaBatch forSingleToken(int tokenId, int position, int seqId) {
        LlamaBatch batch = new LlamaBatch(1, 1);
        batch.add(tokenId, position, seqId, true);
        return batch;
    }
    
    /**
     * Create a batch from an array of tokens (common for prefill phase)
     */
    public static LlamaBatch forTokens(int[] tokens, int startPos, int seqId, boolean lastLogits) {
        if (tokens == null || tokens.length == 0) {
            throw new IllegalArgumentException("tokens must not be null or empty");
        }
        
        LlamaBatch batch = new LlamaBatch(tokens.length, 1);
        
        for (int i = 0; i < tokens.length; i++) {
            // Only compute logits for the last token (in prefill) or as requested
            boolean computeLogits = !lastLogits || (i == tokens.length - 1);
            
            batch.add(tokens[i], startPos + i, seqId, computeLogits);
        }
        
        return batch;
    }
    
    /**
     * Add a token to the batch
     *
     * @param tokenId       Token ID
     * @param position      Position in sequence
     * @param seqId         Sequence ID (0 for single conversation)
     * @param computeLogits Whether to compute logits for this token
     */
    public void add(int tokenId, int position, int seqId, boolean computeLogits) {
        append(tokenId, position, computeLogits, seqId);
    }
    
    /**
     * Add a token that belongs to several sequences, such as the shared start of two texts
     *
     * @param seqIds The sequences, at most as many as the batch was created for
     */
    public void add(int tokenId, int position, int[] seqIds, boolean computeLogits) {
        append(tokenId, position, computeLogits, seqIds);
    }
    
    /**
     * Add an embedding in place of a token. Not available on llama.cpp builds without llama_batch_ext.
     *
     * @param embedding Vector of the model's embedding size. Some models scale the embeddings of their tokens, and
     *                  this one is used as it is
     * @param positions Position in sequence. Models with 2D positions, such as Qwen2.5-VL, can take one for each
     *                  dimension (time, row, column)
     */
    public void addEmbedding(float[] embedding, int[] positions, int seqId, boolean computeLogits) {
        if (embedding.length == 0) throw new IllegalArgumentException("The embedding is empty");
        if (positions.length < 1 || positions.length > MAX_POSITIONS) {
            throw new IllegalArgumentException("Expected 1 to " + MAX_POSITIONS + " positions, got " + positions.length);
        }
        append(-1, positions[0], computeLogits, seqId);
        embeddings.put(nTokens - 1, new Embedding(embedding.clone(), positions.clone()));
    }
    
    private void append(int tokenId, int position, boolean computeLogits, int... sequences) {
        ensureNotClosed();
        
        if (nTokens >= maxTokens) {
            throw new IllegalStateException("Batch is full");
        }
        
        if (position < 0) {
            throw new IllegalArgumentException("position must be >= 0, got " + position);
        }
        
        if (sequences.length < 1 || sequences.length > maxSequences) {
            throw new IllegalArgumentException("Expected 1 to " + maxSequences + " sequences, got " + sequences.length);
        }
        
        for (int seqId : sequences) {
            if (seqId < 0) throw new IllegalArgumentException("seqId must be >= 0, got " + seqId);
        }
        
        tokenPtr.setAtIndex(ValueLayout.JAVA_INT, nTokens, tokenId);
        posPtr.setAtIndex(ValueLayout.JAVA_INT, nTokens, position);
        nSeqIdPtr.setAtIndex(ValueLayout.JAVA_INT, nTokens, sequences.length);
        MemorySegment.copy(sequences, 0, seqIds, ValueLayout.JAVA_INT, (long) nTokens * maxSequences * Integer.BYTES, sequences.length);
        logitsPtr.setAtIndex(ValueLayout.JAVA_BYTE, nTokens, (byte) (computeLogits ? 1 : 0));
        
        nTokens++;
        LlamaBindings.BATCH_N_TOKENS.set(batchSegment, 0L, nTokens);
    }
    
    /**
     * Copy the entries into a llama_batch_ext
     *
     * @return false if llama.cpp refuses an entry, for example because its token or sequence does not exist
     */
    boolean copyTo(MemorySegment target) throws Throwable {
        ensureNotClosed();
        BatchBindings.llama_batch_ext_clear.invoke(target);
        for (int i = 0; i < nTokens; i++) {
            long first = (long) i * maxSequences;
            int seqId = seqIds.getAtIndex(ValueLayout.JAVA_INT, first);
            Embedding embedding = embeddings.get(i);
            int index;
            MemorySegment position = posPtr.asSlice((long) i * Integer.BYTES);
            if (embedding == null) {
                index = (int) BatchBindings.llama_batch_ext_add_token.invoke(target, seqId, tokenPtr.getAtIndex(ValueLayout.JAVA_INT, i));
                if (index < 0 || !(boolean) BatchBindings.llama_batch_ext_set_pos.invoke(target, index, position)) return false;
            } else {
                try (Arena arena = Arena.ofConfined()) {
                    MemorySegment vector = arena.allocate(LlamaBindings.EMBD_LAYOUT);
                    vector.set(ValueLayout.ADDRESS, 0, arena.allocateFrom(ValueLayout.JAVA_FLOAT, embedding.values()));
                    vector.set(ValueLayout.JAVA_LONG, 8, 1);
                    vector.set(ValueLayout.JAVA_LONG, 16, embedding.values().length);
                    index = (int) BatchBindings.llama_batch_ext_add_embd.invoke(target, seqId, vector);
                    
                    // llama.cpp reads as many positions as the model has
                    int[] all = Arrays.copyOf(embedding.positions(), MAX_POSITIONS);
                    if (embedding.positions().length == 1) Arrays.fill(all, all[0]);
                    if (index < 0 || !(boolean) BatchBindings.llama_batch_ext_set_pos.invoke(target, index,
                            arena.allocateFrom(ValueLayout.JAVA_INT, all))) return false;
                }
            }
            for (int s = 1; s < nSeqIdPtr.getAtIndex(ValueLayout.JAVA_INT, i); s++) {
                if (!(boolean) BatchBindings.llama_batch_ext_add_seq.invoke(target, index, seqIds.getAtIndex(ValueLayout.JAVA_INT, first + s))) return false;
            }
            if (!(boolean) BatchBindings.llama_batch_ext_set_output_logits.invoke(target, index,
                    logitsPtr.getAtIndex(ValueLayout.JAVA_BYTE, i) != 0)) return false;
        }
        return true;
    }
    
    /**
     * Get the native memory segment for this batch
     * Used when calling llama_decode, which llama.cpp replaced with llama_process
     */
    public MemorySegment getSegment() {
        ensureNotClosed();
        if (!embeddings.isEmpty()) {
            throw new UnsupportedOperationException("The loaded llama.cpp build is too old for embeddings in a batch");
        }
        return batchSegment;
    }
    
    /**
     * Get current number of tokens in batch
     */
    public int size() {
        return nTokens;
    }
    
    /**
     * Get maximum capacity
     */
    public int capacity() {
        return maxTokens;
    }
    
    /**
     * Check if batch is empty
     */
    public boolean isEmpty() {
        return nTokens == 0;
    }
    
    /**
     * Check if batch is full
     */
    public boolean isFull() {
        return nTokens >= maxTokens;
    }
    
    /**
     * Clear the batch (reset to empty)
     */
    public void clear() {
        ensureNotClosed();

        nTokens = 0;
        embeddings.clear();
        LlamaBindings.BATCH_N_TOKENS.set(batchSegment, 0L, 0);
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        batchArena.close();
    }
    
    /**
     * Checks if this batch has been closed.
     *
     * @return true if close() has been called
     */
    public boolean isClosed() {
        return closed.get();
    }
    
    /**
     * Ensures this batch is not closed.
     *
     * @throws IllegalStateException if batch is closed
     */
    private void ensureNotClosed() {
        if (closed.get()) {
            throw new IllegalStateException("Batch has been closed");
        }
    }

    @Override
    public String toString() {
        return String.format("LlamaBatch[size=%d/%d, closed=%b]", nTokens, maxTokens, closed.get());
    }
}