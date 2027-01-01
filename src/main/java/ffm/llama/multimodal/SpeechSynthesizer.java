package ffm.llama.multimodal;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.binding.MtmdBindings;
import ffm.llama.context.LlamaContext;
import ffm.llama.jinja.Template;
import ffm.llama.jinja.TtsNorm;
import ffm.llama.model.LlamaModel;
import ffm.llama.model.SpecialTokens;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.lang.foreign.ValueLayout;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

/**
 * Speaks text with a model that makes audio, as llama.cpp's {@code llama-tts} and its server do: the model reads the
 * prompt, and llama.cpp's audio generation helper turns its output into audio frame by frame. This API of llama.cpp is
 * experimental and may change. Not thread-safe.
 * <p>Models: Qwen3-TTS, Pocket TTS, Soprano, LFM3-Audio, Chatterbox, Kokoro, VoxCPM2 and the others of
 * {@link Info#type()}.
 * <pre>{@code
 * try (SpeechSynthesizer tts = new SpeechSynthesizer(projector, context)) {
 *     Files.write(Path.of("hello.wav"), tts.speak("Hello world").toWav());
 * }
 * }</pre>
 */
public final class SpeechSynthesizer implements AutoCloseable {
    
    /**
     * What a projector can speak
     *
     * @param type       llama.cpp's name of the pipeline, such as {@code LFM3A} or {@code QWEN3TTS}; {@code NONE} if it cannot speak
     * @param sampleRate samples a second of its audio
     * @param channels   1 for mono, 2 for stereo
     * @param variant    the name of the weights' variant, or null
     * @param voices     its named voices; the first is the default. Empty if it names voices in its prompt instead
     */
    public record Info(String type, int sampleRate, int channels, String variant, List<String> voices) {
        public boolean canSpeak() {
            return !type.equals("NONE");
        }
    }
    
    private static final String[] TYPES = {"NONE", "QWEN3TTS", "POCKETTTS", "SOPRANO", "LFM3A", "CHATTERBOX", "DRAMA3", "ZONOS3",
            "YUE2", "MINIMAX_MUSIC3", "FISH_S2", "MOSHI", "KOKORO", "TINY_VOCA", "VOXCPM2", "REVERB"};
    
    private final MultimodalProjector projector;
    private final LlamaContext context;
    private final LlamaModel model;
    private final LlamaSampler.SamplerConfig sampling;
    private final MemorySegment handle;
    private final Info info;
    private volatile TtsNorm.Functions functions;
    
    /** With the sampling that the model file recommends for the text model */
    public SpeechSynthesizer(MultimodalProjector projector, LlamaContext context) {
        this(projector, context, projector.getModel().recommendedSampling().build());
    }
    
    /**
     * @param sampling how the text model picks its codes, which some pipelines take in place of its hidden state
     * @throws UnsupportedOperationException if the projector cannot speak, or the loaded libmtmd is older than b13576,
     *                                       whose speech structs LlamaFFM does not know
     * @throws IllegalStateException if the context cannot run the model's pipeline, for example because it is too small
     */
    public SpeechSynthesizer(MultimodalProjector projector, LlamaContext context, LlamaSampler.SamplerConfig sampling) {
        this.projector = projector;
        this.context = context;
        this.model = projector.getModel();
        this.sampling = sampling;
        this.info = info(projector);
        if (!info.canSpeak()) throw new UnsupportedOperationException("This projector does not make audio");
        try {
            handle = (MemorySegment) MtmdBindings.mtmd_helper_gen_audio_init.invokeExact(context.ptr(), projector.ptr());
        } catch (Throwable t) {
            throw NativeCalls.failure("Creating the SpeechSynthesizer failed", t, IllegalStateException::new);
        }
        if (handle.equals(MemorySegment.NULL)) {
            throw new IllegalStateException("The context cannot run this model's speech; try a larger context, and enable logging to see why");
        }
    }
    
    /**
     * What a projector can speak
     *
     * @throws UnsupportedOperationException if the loaded libmtmd is older than b13576, whose speech structs LlamaFFM
     *                                       does not know
     */
    public static Info info(MultimodalProjector projector) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = (MemorySegment) MtmdBindings.mtmd_gen_audio_get_info.invokeExact((SegmentAllocator) arena, projector.ptr());
            int type = out.get(ValueLayout.JAVA_INT, 0);
            MemorySegment variant = out.get(ValueLayout.ADDRESS, 16);
            int voiceCount = out.get(ValueLayout.JAVA_INT, 24);
            List<String> voices = new ArrayList<>();
            for (int i = 0; i < voiceCount; i++) {
                MemorySegment name = (MemorySegment) MtmdBindings.mtmd_gen_audio_voice_name.invokeExact(projector.ptr(), i);
                if (name.equals(MemorySegment.NULL)) break;
                voices.add(NativeMemoryUtils.readCString(name));
            }
            return new Info(type >= 0 && type < TYPES.length ? TYPES[type] : "TYPE_" + type, out.get(ValueLayout.JAVA_INT, 4),
                    out.get(ValueLayout.JAVA_INT, 8), variant.equals(MemorySegment.NULL) ? null : NativeMemoryUtils.readCString(variant),
                    List.copyOf(voices));
        } catch (Throwable t) {
            throw NativeCalls.failure("SpeechSynthesizer.info failed", t, IllegalStateException::new);
        }
    }
    
    public Info getInfo() {
        return info;
    }
    
    /**
     * The prompt for the text to speak, from the model's {@code tts} chat template as llama.cpp renders it, or the text
     * itself if the model has none. The template gets llama.cpp's text normalization functions and the model's
     * dictionaries; {@code tts_g2p} has no pronunciations here, so use {@link #prompt(String, String, String)} for a
     * model whose projector has a letter-to-sound model.
     */
    public static String prompt(LlamaModel model, String text, String language, String voice) {
        return prompt(model, text, language, voice, new TtsNorm.Functions(dictionaries(model), null));
    }
    
    /** The prompt for the text to speak, with the pronunciations of this projector's letter-to-sound model */
    public String prompt(String text, String language, String voice) {
        return prompt(model, text, language, voice, functions());
    }
    
    private static String prompt(LlamaModel model, String text, String language, String voice, TtsNorm.Functions functions) {
        String source = model.getChatTemplate("tts");
        if (source == null || source.isEmpty()) return text;
        SpecialTokens special = model.getSpecialTokens();
        String bos = special.bos() >= 0 ? model.tokenToString(special.bos()) : "";
        String eos = special.eos() >= 0 ? model.tokenToString(special.eos()) : "";
        Template.Variables variables = new Template.Variables()
                .speech(functions)
                .trusted("messages", List.of(Map.of("role", "user", "content", text)))
                .trusted("language", language == null ? "" : language)
                .trusted("voice", voice == null ? "" : voice)
                .trusted("bos_token", bos)
                .trusted("eos_token", eos);
        StringBuilder out = new StringBuilder();
        for (Template.Part part : Template.parse(source).renderParts(variables, ZonedDateTime.now())) out.append(part.text());
        return out.toString();
    }
    
    /**
     * The model's dictionaries for a speech template's {@code tts_dict}, listed by name in {@code tokenizer.tts_dicts}.
     * A dictionary without a value for each key is left out, as llama.cpp does
     */
    public static Map<String, TtsNorm.Dictionary> dictionaries(LlamaModel model) {
        List<String> names = model.getMetadataList("tokenizer.tts_dicts");
        if (names == null) return Map.of();
        Map<String, TtsNorm.Dictionary> out = new LinkedHashMap<>();
        for (String name : names) {
            List<String> keys = model.getMetadataList("tokenizer.tts_dict." + name + ".keys");
            List<String> values = model.getMetadataList("tokenizer.tts_dict." + name + ".values");
            if (keys == null || values == null || keys.size() != values.size()) continue;
            out.put(name, new TtsNorm.Dictionary(keys, values));
        }
        return out;
    }
    
    private TtsNorm.Functions functions() {
        TtsNorm.Functions f = functions;
        if (f == null) functions = f = new TtsNorm.Functions(dictionaries(model), this::pronounce);
        return f;
    }
    
    /**
     * The pronunciation of a word by the projector's letter-to-sound model, as phonemes separated by spaces in the
     * model's notation, or an empty string if it has none
     */
    public String pronounce(String word) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nativeWord = arena.allocateFrom(word);
            long size = 256;
            while (true) {
                MemorySegment buffer = arena.allocate(size);
                int n = (int) MtmdBindings.mtmd_gen_audio_g2p.invokeExact(projector.ptr(), nativeWord, buffer, size);
                if (n >= 0) return n == 0 ? "" : buffer.getString(0);
                if (size >= 1 << 20) return "";
                size *= 4;
            }
        } catch (UnsupportedOperationException e) {
            return "";
        } catch (Throwable t) {
            throw NativeCalls.failure("SpeechSynthesizer.pronounce failed", t, IllegalStateException::new);
        }
    }
    
    /** Speak with the default options */
    public Speech speak(String text) {
        return speak(text, SpeechOptions.defaults(), null);
    }
    
    public Speech speak(String text, SpeechOptions options) {
        return speak(text, options, null);
    }
    
    /**
     * Speak text
     *
     * @param onAudio called with each piece of audio as it is made, the channels interleaved. Returns false to stop.
     *                Null to get all of it at the end
     * @return all the audio
     * @throws IllegalArgumentException if the model does not take one of the options, or does not have the voice
     */
    public Speech speak(String text, SpeechOptions options, Predicate<float[]> onAudio) {
        boolean stream = onAudio != null;
        MemorySegment voice = MemorySegment.NULL;
        String voiceName = options.voice();
        try (Arena arena = Arena.ofConfined()) {
            // A model with named voices needs one, the first by default; other models name the voice in the prompt
            if (!info.voices().isEmpty() && (voiceName != null || options.speakerReference() == null)) {
                if (options.speakerReference() != null) throw new IllegalArgumentException("Give a voice or a speaker reference, not both");
                if (voiceName == null) voiceName = info.voices().getFirst();
                voice = (MemorySegment) MtmdBindings.mtmd_gen_audio_get_voice.invokeExact(projector.ptr(), arena.allocateFrom(voiceName));
                if (voice.equals(MemorySegment.NULL)) throw new IllegalArgumentException("No voice \"" + voiceName + "\"; the model has " + info.voices());
            }
            String prompt = prompt(text, options.language(), voiceName);
            
            MtmdBindings.mtmd_helper_gen_audio_reset.invokeExact(handle);
            context.setEmbeddings(true);
            context.kvCache().clearKvCache();
            
            MemorySegment input = (MemorySegment) MtmdBindings.mtmd_helper_gen_audio_inp_default.invokeExact((SegmentAllocator) arena);
            MemorySegment promptBytes = arena.allocateFrom(prompt);
            MtmdBindings.GEN_STREAM.set(input, 0L, stream);
            MtmdBindings.GEN_SEQ_ID.set(input, 0L, 0);
            MtmdBindings.GEN_PROMPT.set(input, 0L, promptBytes);
            MtmdBindings.GEN_PROMPT_LEN.set(input, 0L, promptBytes.byteSize() - 1);
            MemorySegment speaker = !voice.equals(MemorySegment.NULL) ? voice
                    : options.speakerReference() != null ? options.speakerReference().ptr() : MemorySegment.NULL;
            MtmdBindings.GEN_SPEAKER_REF.set(input, 0L, speaker);
            MtmdBindings.GEN_SPEAKER_REF_TEXT.set(input, 0L, options.speakerText() == null ? MemorySegment.NULL : arena.allocateFrom(options.speakerText()));
            MtmdBindings.GEN_LANG.set(input, 0L, arena.allocateFrom(options.language() == null ? "" : options.language()));
            MtmdBindings.GEN_TOP_K.set(input, 0L, options.topK() > 0 ? options.topK() : sampling.topK);
            MtmdBindings.GEN_TOP_P.set(input, 0L, options.topP() > 0 ? options.topP() : sampling.topP);
            if (options.temperature() >= 0) MtmdBindings.GEN_TEMP.set(input, 0L, options.temperature());
            MtmdBindings.GEN_SEED.set(input, 0L, options.seed() < 0 ? -1 : (int) options.seed());
            MtmdBindings.GEN_SPEED.set(input, 0L, options.speed());
            MtmdBindings.GEN_LOUDNESS.set(input, 0L, options.loudness());
            MtmdBindings.GEN_CFG_SCALE.set(input, 0L, options.cfgScale());
            MtmdBindings.GEN_FLOW_STEPS.set(input, 0L, options.flowSteps());
            MtmdBindings.GEN_OUT_TYPE.set(input, 0L, 0); // raw F32 PCM
            
            int set = (int) MtmdBindings.mtmd_helper_gen_audio_set_input.invokeExact(handle, input);
            if (set == 2) throw new IllegalArgumentException("The model does not take these speech options");
            if (set != 0) throw new IllegalStateException("llama.cpp could not start the speech; enable logging to see why");
            
            int batch = (int) ffm.llama.binding.BatchBindings.llama_n_batch.invoke(context.ptr());
            while (true) {
                int left = (int) MtmdBindings.mtmd_helper_gen_audio_step_prompt.invokeExact(handle, batch);
                if (left < 0) throw new IllegalStateException("Reading the speech prompt failed");
                if (left == 0) break;
            }
            
            try (LlamaSampler sampler = new LlamaSampler(sampling, model.vocabPtr())) {
                int modelLimit = (int) MtmdBindings.mtmd_helper_gen_audio_max_frames.invokeExact(handle);
                int maxFrames = options.maxFrames() > 0 ? options.maxFrames() : modelLimit > 0 ? modelLimit : Integer.MAX_VALUE;
                int sampled = sampler.sample(context, -1);
                // The hidden state of the prompt's last token, copied because the next decode writes over it
                int embd = model.getEmbeddingSize();
                MemorySegment last = (MemorySegment) LlamaBindings.llama_get_embeddings_ith.invokeExact(context.ptr(), -1);
                if (last.equals(MemorySegment.NULL)) throw new IllegalStateException("The context gave no hidden state");
                MemorySegment state = arena.allocate(ValueLayout.JAVA_FLOAT, embd);
                MemorySegment.copy(last.reinterpret((long) embd * Float.BYTES), 0, state, 0, (long) embd * Float.BYTES);
                
                MemorySegment next = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment stop = arena.allocate(ValueLayout.JAVA_BOOLEAN);
                List<float[]> pieces = new ArrayList<>();
                boolean keepGoing = true;
                int frames = 0;
                while (frames < maxFrames && keepGoing) {
                    stop.set(ValueLayout.JAVA_BOOLEAN, 0, false);
                    next.set(ValueLayout.ADDRESS, 0, MemorySegment.NULL);
                    int result = (int) MtmdBindings.mtmd_helper_gen_audio_step_gen.invokeExact(handle, sampled, state, next, stop);
                    if (result != 0) throw new IllegalStateException("Making audio failed at frame " + frames);
                    MemorySegment hidden = next.get(ValueLayout.ADDRESS, 0);
                    // End of speech without a new frame
                    if (hidden.equals(MemorySegment.NULL)) break;
                    state = hidden;
                    frames++;
                    boolean stopped = stop.get(ValueLayout.JAVA_BOOLEAN, 0);
                    if (stream) {
                        float[] piece = output(arena);
                        if (piece.length > 0) {
                            pieces.add(piece);
                            keepGoing = onAudio.test(piece);
                        }
                    }
                    if (stopped) break;
                    sampled = sampler.sample(context, -1);
                }
                if (stream) {
                    int flushed = (int) MtmdBindings.mtmd_helper_gen_audio_flush.invokeExact(handle);
                    if (flushed != 0) throw new IllegalStateException("llama.cpp could not finish the audio");
                    float[] piece = output(arena);
                    if (piece.length > 0) {
                        pieces.add(piece);
                        onAudio.test(piece);
                    }
                } else {
                    pieces.add(output(arena));
                }
                return new Speech(concat(pieces), info.sampleRate(), Math.max(1, info.channels()));
            }
        } catch (Throwable t) {
            throw NativeCalls.failure("Speaking failed", t, IllegalStateException::new);
        } finally {
            if (!voice.equals(MemorySegment.NULL)) {
                try {
                    MtmdBindings.mtmd_bitmap_free.invokeExact(voice);
                } catch (Throwable ignored) {
                    // nothing to do
                }
            }
        }
    }
    
    /** The audio made since the last call in stream mode, or all of it */
    private float[] output(Arena arena) throws Throwable {
        MemorySegment rate = arena.allocate(ValueLayout.JAVA_INT);
        MemorySegment data = arena.allocate(ValueLayout.ADDRESS);
        MemorySegment length = arena.allocate(ValueLayout.JAVA_LONG);
        int result = (int) MtmdBindings.mtmd_helper_gen_audio_get_output.invokeExact(handle, rate, data, length, MemorySegment.NULL);
        if (result != 0) throw new IllegalStateException("llama.cpp could not give the audio");
        long bytes = length.get(ValueLayout.JAVA_LONG, 0);
        if (bytes <= 0) return new float[0];
        return data.get(ValueLayout.ADDRESS, 0).reinterpret(bytes).toArray(ValueLayout.JAVA_FLOAT);
    }
    
    private static float[] concat(List<float[]> pieces) {
        int size = pieces.stream().mapToInt(p -> p.length).sum();
        float[] all = new float[size];
        int at = 0;
        for (float[] piece : pieces) {
            System.arraycopy(piece, 0, all, at, piece.length);
            at += piece.length;
        }
        return all;
    }
    
    @Override
    public void close() {
        try {
            MtmdBindings.mtmd_helper_gen_audio_free.invokeExact(handle);
        } catch (Throwable t) {
            throw NativeCalls.failure("SpeechSynthesizer.close failed", t, IllegalStateException::new);
        }
    }
}
