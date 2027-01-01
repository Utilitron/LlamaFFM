package ffm.llama.context.state;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.utils.NativeCalls;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * State‑save and state‑load operations for a context.
 */
public class ContextStateIO {
    
    private final MemorySegment ctx;
    
    public ContextStateIO(MemorySegment ctx) {
        this.ctx = ctx;
    }
    
    /**
     * Get the size of the context state in bytes
     * Used to allocate buffers for state saving
     */
    public long getStateSize() {
        try {
            return (long) LlamaBindings.llama_state_get_size.invoke(ctx);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to get state size", t);
        }
    }
    
    /**
     * Save context state to a memory segment
     * Returns number of bytes written
     * <p>
     * Used for checkpointing or offloading to SSD
     */
    public long saveState(MemorySegment dst, long dstSize) {
        try {
            return (long) LlamaBindings.llama_state_get_data.invoke(ctx, dst, dstSize);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to save state", t);
        }
    }
    
    /**
     * Load context state from a memory segment
     * Returns number of bytes read
     */
    public long loadState(MemorySegment src, long srcSize) {
        try {
            return (long) LlamaBindings.llama_state_set_data.invoke(ctx, src, srcSize);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load state", t);
        }
    }
    
    /**
     * Save a specific sequence to a file
     * For SSD offloading
     */
    public long saveSequenceToFile(String filePath, int seqId) {
        return saveSequenceToFile(filePath, seqId, new int[0]);
    }
    
    /**
     * Save a sequence to a file, together with its tokens, so that the text can be continued after a restart.
     *
     * @return number of bytes written
     */
    public long saveSequenceToFile(String filePath, int seqId, int[] tokens) {
        requireSequence(seqId);
        try (Arena arena = Arena.ofConfined()) {
            long written = (long) LlamaBindings.llama_state_seq_save_file.invoke(ctx, arena.allocateFrom(filePath), seqId,
                    arena.allocateFrom(ValueLayout.JAVA_INT, tokens), (long) tokens.length);
            if (written == 0) throw new RuntimeException("Failed to save sequence to " + filePath);
            return written;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to save sequence to file", t);
        }
    }
    
    /**
     * Load a sequence from a file
     * Used to restore from SSD storage
     *
     * @return number of bytes read, or 0 if the file does not fit this context
     */
    public long loadSequenceFromFile(String filePath, int seqId) {
        return loadSequence(filePath, seqId, new int[1][]);
    }
    
    /**
     * Load a sequence from a file, and get the tokens that were saved with it.
     *
     * @return the tokens, empty if the file has none
     */
    public int[] loadSequenceTokensFromFile(String filePath, int seqId) {
        int[][] tokens = new int[1][];
        if (loadSequence(filePath, seqId, tokens) == 0) throw new RuntimeException("Failed to load sequence. The file is missing, damaged or from another model: " + filePath);
        return tokens[0];
    }
    
    private long loadSequence(String filePath, int seqId, int[][] savedTokens) {
        requireSequence(seqId);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment path = arena.allocateFrom(filePath);
            int capacity = readTokenCount(filePath);
            // A NULL token buffer only queries the token count and restores nothing, so it is never empty
            MemorySegment tokens = arena.allocate(ValueLayout.JAVA_INT, Math.max(1, capacity));
            MemorySegment count = arena.allocate(ValueLayout.JAVA_LONG);
            long read = (long) LlamaBindings.llama_state_seq_load_file.invoke(ctx, path, seqId, tokens, (long) capacity, count);
            if (read != 0) savedTokens[0] = tokens.asSlice(0, 4 * count.get(ValueLayout.JAVA_LONG, 0)).toArray(ValueLayout.JAVA_INT);
            return read;
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load sequence from file", t);
        }
    }
    
    /**
     * Save all sequences to a file, together with their tokens.
     */
    public void saveStateToFile(String filePath, int[] tokens) {
        try (Arena arena = Arena.ofConfined()) {
            if (!(boolean) LlamaBindings.llama_state_save_file.invoke(ctx, arena.allocateFrom(filePath),
                    arena.allocateFrom(ValueLayout.JAVA_INT, tokens), (long) tokens.length)) {
                throw new RuntimeException("Failed to save state to " + filePath);
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to save state to file", t);
        }
    }
    
    /**
     * Load all sequences from a file, in place of the current ones.
     *
     * @return the tokens that were saved with them
     */
    public int[] loadStateFromFile(String filePath) {
        try (Arena arena = Arena.ofConfined()) {
            int capacity = readTokenCount(filePath);
            MemorySegment tokens = arena.allocate(ValueLayout.JAVA_INT, Math.max(1, capacity));
            MemorySegment count = arena.allocate(ValueLayout.JAVA_LONG);
            if (!(boolean) LlamaBindings.llama_state_load_file.invoke(ctx, arena.allocateFrom(filePath), tokens, (long) capacity, count)) {
                throw new RuntimeException("Failed to load state. The file is missing, damaged or from another model: " + filePath);
            }
            return tokens.asSlice(0, 4 * count.get(ValueLayout.JAVA_LONG, 0)).toArray(ValueLayout.JAVA_INT);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load state from file", t);
        }
    }
    
    /**
     * Copy a sequence out of the context, to put it back or into another sequence later.
     */
    public byte[] saveSequence(int seqId, SequenceStateOption... options) {
        requireSequence(seqId);
        int flags = flags(options);
        try (Arena arena = Arena.ofConfined()) {
            long size = (long) LlamaBindings.llama_state_seq_get_size_ext.invoke(ctx, seqId, flags);
            if (size == 0) throw new RuntimeException("Failed to get the size of sequence " + seqId);
            MemorySegment state = arena.allocate(size);
            long written = (long) LlamaBindings.llama_state_seq_get_data_ext.invoke(ctx, state, size, seqId, flags);
            if (written == 0) throw new RuntimeException("Failed to save sequence " + seqId);
            return state.asSlice(0, written).toArray(ValueLayout.JAVA_BYTE);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to save sequence " + seqId, t);
        }
    }
    
    /**
     * Put a copy from {@link #saveSequence} into a sequence. It must come from a context with the same model and
     * settings, and the options must be the same as for saving.
     */
    public void loadSequence(byte[] state, int seqId, SequenceStateOption... options) {
        requireSequence(seqId);
        try (Arena arena = Arena.ofConfined()) {
            long read = (long) LlamaBindings.llama_state_seq_set_data_ext.invoke(ctx,
                    arena.allocateFrom(ValueLayout.JAVA_BYTE, state), (long) state.length, seqId, flags(options));
            if (read == 0) throw new RuntimeException("Failed to load sequence " + seqId + ". The state does not fit this context");
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to load sequence " + seqId, t);
        }
    }
    
    private static int flags(SequenceStateOption... options) {
        int flags = 0;
        for (SequenceStateOption option : options) flags |= option.getValue();
        return flags;
    }
    
    private void requireSequence(int seqId) {
        try {
            // llama.cpp ends the program if the sequence does not exist
            int sequences = (int) LlamaBindings.llama_n_seq_max.invoke(ctx);
            if (seqId < 0 || seqId >= sequences) {
                throw new IllegalArgumentException("Invalid sequence " + seqId + ". The context has " + sequences + ", see ModelConfig.maxSequences");
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the number of sequences", t);
        }
    }
    
    /** Both file types start with a magic number, a version and the number of tokens. 0 if the file cannot be read */
    private static int readTokenCount(String filePath) {
        try (InputStream file = Files.newInputStream(Path.of(filePath))) {
            byte[] header = file.readNBytes(12);
            if (header.length < 12) return 0;
            int count = ByteBuffer.wrap(header).order(ByteOrder.nativeOrder()).getInt(8);
            return count < 0 || 12 + 4L * count > Files.size(Path.of(filePath)) ? 0 : count;
        } catch (IOException e) {
            return 0;
        }
    }
}
