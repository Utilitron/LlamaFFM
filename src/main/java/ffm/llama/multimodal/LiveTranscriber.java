package ffm.llama.multimodal;

import ffm.llama.batch.LlamaBatch;
import ffm.llama.binding.MtmdBindings;
import ffm.llama.context.LlamaContext;
import ffm.llama.jinja.Template;
import ffm.llama.model.LlamaModel;
import ffm.llama.model.SpecialTokens;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.Utf8StreamDecoder;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Writes down speech as it arrives, as llama.cpp's server does for live transcription: the audio goes through an
 * {@link AudioStream}, its rows go into the context, and the model writes the text. Not thread-safe.
 * <pre>{@code
 * try (LiveTranscriber live = new LiveTranscriber(projector, context)) {
 *     while (recording) System.out.print(live.push(nextSamples()));
 *     System.out.print(live.finish());
 * }
 * }</pre>
 */
public final class LiveTranscriber implements AutoCloseable {
    
    private final LlamaModel model;
    private final LlamaContext context;
    private final AudioStream stream;
    private final LlamaSampler sampler;
    private final int chunk;
    private final ArrayDeque<float[]> pending = new ArrayDeque<>();
    private final StringBuilder text = new StringBuilder();
    private final Utf8StreamDecoder decoder = new Utf8StreamDecoder();
    private int position;
    private int lastToken = -1;
    private boolean finished;
    
    /** Greedy, with the model's own live prompt if it has one */
    public LiveTranscriber(MultimodalProjector projector, LlamaContext context) {
        this(projector, context, LlamaSampler.SamplerConfig.greedy(), livePrompt(projector.getModel()));
    }
    
    /**
     * @param sampler how to pick the text. llama.cpp's bias for the prompt is added to it
     * @param prompt  tokens that open the stream, or none
     * @throws UnsupportedOperationException if the projector has no live audio
     */
    public LiveTranscriber(MultimodalProjector projector, LlamaContext context, LlamaSampler.SamplerConfig sampler, int[] prompt) {
        this.model = projector.getModel();
        this.context = context;
        this.stream = AudioStream.open(projector, 0, prompt);
        try {
            Map<Integer, Float> bias = new HashMap<>(sampler.logitBias);
            if (prompt.length > 0) bias.putAll(logitBias(projector));
            this.sampler = new LlamaSampler(sampler.toBuilder().logitBias(bias).build(), model.vocabPtr());
        } catch (RuntimeException e) {
            stream.close();
            throw e;
        }
        this.chunk = Math.max(1, projector.getAudioSampleRate() * stream.getStepMs() / 1000);
        context.kvCache().clearKvCache();
    }
    
    /**
     * The tokens of the model's {@code asr} chat template, which sets it to write down speech live, as LFM3-Audio has.
     * Empty if the model has none
     */
    public static int[] livePrompt(LlamaModel model) {
        String source = model.getChatTemplate("asr");
        if (source == null || source.isEmpty()) return new int[0];
        SpecialTokens special = model.getSpecialTokens();
        String bos = special.bos() >= 0 ? model.tokenToString(special.bos()) : "";
        String prompt = Template.parse(source).render(Map.of("bos_token", bos, "messages", List.of(), "add_generation_prompt", true));
        return model.tokenize(prompt, false, true);
    }
    
    /** The bias that llama.cpp puts on the text while a stream with a prompt is written down */
    static Map<Integer, Float> logitBias(MultimodalProjector projector) {
        try (Arena arena = Arena.ofConfined()) {
            int size = (int) MtmdBindings.mtmd_helper_audio_stream_get_logit_bias.invokeExact(projector.ptr(), projector.getModel().ptr(), MemorySegment.NULL, 0);
            Map<Integer, Float> bias = new HashMap<>();
            if (size <= 0) return bias;
            MemorySegment out = arena.allocate(MtmdBindings.LOGIT_BIAS, size);
            int n = (int) MtmdBindings.mtmd_helper_audio_stream_get_logit_bias.invokeExact(projector.ptr(), projector.getModel().ptr(), out, size);
            for (int i = 0; i < Math.min(n, size); i++) {
                bias.put(out.get(ValueLayout.JAVA_INT, i * 8L), out.get(ValueLayout.JAVA_FLOAT, i * 8L + 4));
            }
            return bias;
        } catch (Throwable t) {
            throw NativeCalls.failure("LiveTranscriber.logitBias failed", t, IllegalStateException::new);
        }
    }
    
    /**
     * Add audio, and write down what it can so far
     *
     * @param samples one channel from -1 to 1, at {@link MultimodalProjector#getAudioSampleRate()}
     * @return the new text, which may be empty
     */
    public String push(float[] samples) {
        if (finished) throw new IllegalStateException("The transcription has ended");
        for (int at = 0; at < samples.length; at += chunk) {
            pending.add(java.util.Arrays.copyOfRange(samples, at, Math.min(samples.length, at + chunk)));
        }
        return run();
    }
    
    /** On a pause: write down everything said so far. More audio can follow */
    public String pause() {
        if (finished) return "";
        StringBuilder out = new StringBuilder(run());
        stream.flush(false);
        out.append(run());
        return out.toString();
    }
    
    /** No more audio: write down the rest, until the model ends */
    public String finish() {
        if (finished) return "";
        StringBuilder out = new StringBuilder(run());
        stream.flush(true);
        while (!finished) {
            String more = run();
            out.append(more);
            if (!finished && more.isEmpty() && pending.isEmpty()) {
                // The stream wants audio that will not come
                break;
            }
        }
        finished = true;
        String tail = decoder.finish();
        text.append(tail);
        out.append(tail);
        return out.toString();
    }
    
    /** All the text so far */
    public String getText() {
        return text.toString();
    }
    
    /** Whether the model has ended the transcription */
    public boolean isFinished() {
        return finished;
    }
    
    /** Steps until the stream needs audio that has not come, or ends. Returns the new text */
    private String run() {
        StringBuilder out = new StringBuilder();
        while (!finished) {
            int rows = stream.step(lastToken);
            if (rows < 0) {
                finished = true;
                break;
            }
            if (rows == 0) {
                float[] next = pending.poll();
                if (next == null) break;
                stream.push(next);
                continue;
            }
            if (stream.isSequenceStart()) {
                // A new sequence: the model starts again, and its text goes on in a new line
                context.kvCache().clearKvCache();
                position = 0;
                if (text.length() + out.length() > 0) out.append('\n');
            }
            float[] data = stream.getRows(rows);
            int size = stream.getEmbeddingSize();
            try (LlamaBatch batch = new LlamaBatch(rows, 1)) {
                for (int i = 0; i < rows; i++) {
                    float[] row = java.util.Arrays.copyOfRange(data, i * size, (i + 1) * size);
                    batch.addEmbedding(row, new int[]{position, position, position, 0}, 0, i == rows - 1);
                    position++;
                }
                int result = context.decoder().decode(batch);
                if (result != 0) throw new IllegalStateException("Decoding the audio failed with code " + result);
            }
            lastToken = sampler.sample(context, -1);
            if (model.isEndOfGeneration(lastToken)) {
                finished = true;
                break;
            }
            // The model writes padding and word boundaries between words
            if (!model.isControlToken(lastToken)) out.append(decoder.decode(model.tokenToBytes(lastToken)));
        }
        text.append(out);
        return out.toString();
    }
    
    @Override
    public void close() {
        stream.close();
        sampler.close();
    }
}
