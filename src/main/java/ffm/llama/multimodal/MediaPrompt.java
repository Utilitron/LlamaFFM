package ffm.llama.multimodal;

import ffm.llama.binding.MtmdBindings;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * A prompt split into text and media chunks by {@link MultimodalProjector#tokenize}. Close it when it has been read.
 */
public final class MediaPrompt implements AutoCloseable {
    
    public enum ChunkType { TEXT, IMAGE, AUDIO }
    
    /**
     * One chunk of a prompt
     *
     * @param tokens    the tokens of a text chunk, empty for media
     * @param tokenCount how many tokens it takes in the context
     * @param positionCount how many positions it takes, which differs from tokenCount only for M-RoPE models
     * @param id        the id of the media it was made from, empty for text
     */
    public record Chunk(ChunkType type, int[] tokens, int tokenCount, int positionCount, String id) {}
    
    private final MemorySegment chunks;
    private final AtomicBoolean closed = new AtomicBoolean();
    
    MediaPrompt(MemorySegment chunks) {
        this.chunks = chunks;
    }
    
    /** @return the chunks, in order */
    public List<Chunk> getChunks() {
        try (Arena arena = Arena.ofConfined()) {
            long size = (long) MtmdBindings.mtmd_input_chunks_size.invokeExact(ptr());
            List<Chunk> list = new ArrayList<>();
            MemorySegment count = arena.allocate(ValueLayout.JAVA_LONG);
            for (long i = 0; i < size; i++) {
                MemorySegment chunk = (MemorySegment) MtmdBindings.mtmd_input_chunks_get.invokeExact(ptr(), i);
                int type = (int) MtmdBindings.mtmd_input_chunk_get_type.invokeExact(chunk);
                int tokenCount = (int) (long) MtmdBindings.mtmd_input_chunk_get_n_tokens.invokeExact(chunk);
                int positions = (int) MtmdBindings.mtmd_input_chunk_get_n_pos.invokeExact(chunk);
                int[] tokens = new int[0];
                String id = "";
                if (type == 0) {
                    MemorySegment text = (MemorySegment) MtmdBindings.mtmd_input_chunk_get_tokens_text.invokeExact(chunk, count);
                    tokens = text.reinterpret(count.get(ValueLayout.JAVA_LONG, 0) * 4).toArray(ValueLayout.JAVA_INT);
                } else {
                    MemorySegment name = (MemorySegment) MtmdBindings.mtmd_input_chunk_get_id.invokeExact(chunk);
                    if (!name.equals(MemorySegment.NULL)) id = NativeMemoryUtils.readCString(name);
                }
                list.add(new Chunk(type == 0 ? ChunkType.TEXT : type == 1 ? ChunkType.IMAGE : ChunkType.AUDIO, tokens, tokenCount, positions, id));
            }
            return list;
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to read the prompt's chunks", t, IllegalStateException::new);
        }
    }
    
    /** @return how many tokens the prompt takes in the context */
    public int getTokenCount() {
        try {
            return (int) (long) MtmdBindings.mtmd_helper_get_n_tokens.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to count the prompt's tokens", t, IllegalStateException::new);
        }
    }
    
    /** @return how many positions the prompt takes, which is more than its tokens for M-RoPE models */
    public int getPositionCount() {
        try {
            return (int) MtmdBindings.mtmd_helper_get_n_pos.invokeExact(ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to count the prompt's positions", t, IllegalStateException::new);
        }
    }
    
    MemorySegment ptr() {
        if (closed.get()) throw new IllegalStateException("The prompt is closed");
        return chunks;
    }
    
    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        try {
            MtmdBindings.mtmd_input_chunks_free.invokeExact(chunks);
        } catch (Throwable t) {
            throw NativeCalls.failure("Failed to free the prompt", t, IllegalStateException::new);
        }
    }
}
