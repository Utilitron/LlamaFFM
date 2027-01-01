package ffm.llama.binding;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.invoke.VarHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static java.lang.foreign.MemoryLayout.PathElement.groupElement;
import static java.lang.foreign.ValueLayout.*;

/**
 * Bindings for libmtmd, the library of llama.cpp that turns images and audio into input for a model.
 * <p>It is a separate file next to the llama library. The first of these that exists is used:
 * the file that the environment variable <code>LLAMA_MTMD_PATH</code> names, the one in the directory
 * of the loaded llama library, and then the system's usual search.
 * <p>Builds from b10660 on are supported. Older builds lay out their structs differently.
 */
public final class MtmdBindings {
    
    static {
        LlamaBindings.init();
    }
    
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP;
    private static final String PROBLEM;
    
    static {
        SymbolLookup lookup = null;
        String problem = null;
        try {
            lookup = open();
            if (lookup.find("mtmd_helper_init_opt_default").isEmpty()) {
                problem = "The loaded libmtmd is older than b10660, which LlamaFFM needs for images and audio";
                lookup = null;
            }
        } catch (IllegalArgumentException e) {
            problem = "libmtmd was not found: " + e.getMessage()
                    + ". It comes with llama.cpp's releases. Put it next to the llama library, or set LLAMA_MTMD_PATH to it";
        }
        LOOKUP = lookup;
        PROBLEM = problem;
    }
    
    private static final MethodHandle THROW;
    
    static {
        try {
            THROW = MethodHandles.lookup().findStatic(MtmdBindings.class, "unsupported",
                    MethodType.methodType(void.class, String.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }
    
    /** mtmd_context_params, the same from b10660 to at least b13876 */
    public static final StructLayout CONTEXT_PARAMS = MemoryLayout.structLayout(
            JAVA_BOOLEAN.withName("use_gpu"),
            MemoryLayout.paddingLayout(7),
            ADDRESS.withName("device"),
            JAVA_BOOLEAN.withName("print_timings"),
            MemoryLayout.paddingLayout(3),
            JAVA_INT.withName("n_threads"),
            ADDRESS.withName("image_marker"),
            ADDRESS.withName("media_marker"),
            JAVA_INT.withName("flash_attn_type"),
            JAVA_BOOLEAN.withName("warmup"),
            MemoryLayout.paddingLayout(3),
            JAVA_INT.withName("image_min_tokens"),
            JAVA_INT.withName("image_max_tokens"),
            ADDRESS.withName("cb_eval"),
            ADDRESS.withName("cb_eval_user_data"),
            JAVA_INT.withName("batch_max_tokens"),
            MemoryLayout.paddingLayout(4),
            ADDRESS.withName("progress_callback"),
            ADDRESS.withName("progress_callback_user_data")
    ).withName("mtmd_context_params");
    
    public static final VarHandle USE_GPU = field("use_gpu");
    public static final VarHandle DEVICE = field("device");
    public static final VarHandle PRINT_TIMINGS = field("print_timings");
    public static final VarHandle N_THREADS = field("n_threads");
    public static final VarHandle MEDIA_MARKER = field("media_marker");
    public static final VarHandle FLASH_ATTN_TYPE = field("flash_attn_type");
    public static final VarHandle WARMUP = field("warmup");
    public static final VarHandle IMAGE_MIN_TOKENS = field("image_min_tokens");
    public static final VarHandle IMAGE_MAX_TOKENS = field("image_max_tokens");
    public static final VarHandle BATCH_MAX_TOKENS = field("batch_max_tokens");
    
    /**
     * mtmd_helper_init_opt. Its size changes between builds, so LlamaFFM only passes on the build's own defaults,
     * in room for more than any build uses. The fields that a build does not write stay zero, their default
     */
    public static final StructLayout HELPER_INIT_OPT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(32, JAVA_LONG).withName("bytes")).withName("mtmd_helper_init_opt");
    
    /*
     * Offsets in mtmd_helper_init_opt of the fields of its first member, mtmd_helper_video_init_params, as b13741 lays
     * them out. LlamaFFM writes only these, over the build's own defaults
     */
    public static final long VIDEO_FPS_TARGET = 0;
    public static final long VIDEO_FFMPEG_BIN_DIR = 8;
    public static final long VIDEO_TIMESTAMP_INTERVAL_MS = 16;
    public static final long VIDEO_NO_SOUNDTRACK = 24;
    public static final long VIDEO_DECODER = 32;
    
    /** mtmd_helper_video_decoder: the functions of a video decoder that the application provides */
    public static final StructLayout VIDEO_DECODER_STRUCT = MemoryLayout.structLayout(
            ADDRESS.withName("open"), ADDRESS.withName("start"), ADDRESS.withName("read_frame"),
            ADDRESS.withName("read_audio"), ADDRESS.withName("close"), ADDRESS.withName("user_data"))
            .withName("mtmd_helper_video_decoder");
    
    /** mtmd_helper_video_stream_info, which a decoder fills in when it opens a video */
    public static final StructLayout VIDEO_STREAM_INFO = MemoryLayout.structLayout(
            JAVA_INT.withName("width"), JAVA_INT.withName("height"), JAVA_FLOAT.withName("fps"), JAVA_INT.withName("n_frames"),
            JAVA_FLOAT.withName("duration"), JAVA_INT.withName("stored_width"), JAVA_INT.withName("stored_height"))
            .withName("mtmd_helper_video_stream_info");
    
    /** mtmd_helper_cap */
    public static final StructLayout HELPER_CAP = MemoryLayout.structLayout(
            JAVA_BOOLEAN.withName("chat"), JAVA_BOOLEAN.withName("vision"), JAVA_BOOLEAN.withName("audio"), JAVA_BOOLEAN.withName("video"),
            JAVA_BOOLEAN.withName("audio_stream"), JAVA_BOOLEAN.withName("audio_duplex"), JAVA_BOOLEAN.withName("text_gen"),
            JAVA_BOOLEAN.withName("audio_gen"), JAVA_BOOLEAN.withName("audio_gen_spk_ref")).withName("mtmd_helper_cap");
    
    /** mtmd_helper_media_meta */
    public static final StructLayout MEDIA_META = MemoryLayout.structLayout(
            JAVA_INT.withName("type"), JAVA_INT.withName("width"), JAVA_INT.withName("height"), JAVA_INT.withName("sample_rate"),
            JAVA_FLOAT.withName("duration"), JAVA_INT.withName("n_frames")).withName("mtmd_helper_media_meta");
    
    /** mtmd_helper_bitmap_wrapper */
    public static final StructLayout BITMAP_WRAPPER = MemoryLayout.structLayout(
            ADDRESS.withName("bitmap"), ADDRESS.withName("video_ctx")).withName("mtmd_helper_bitmap_wrapper");
    
    /** mtmd_input_text */
    public static final StructLayout INPUT_TEXT = MemoryLayout.structLayout(
            ADDRESS.withName("text"),
            JAVA_LONG.withName("text_len"),
            JAVA_BOOLEAN.withName("add_special"),
            JAVA_BOOLEAN.withName("parse_special"),
            MemoryLayout.paddingLayout(6)).withName("mtmd_input_text");
    
    /** mtmd_caps */
    public static final StructLayout CAPS = MemoryLayout.structLayout(
            JAVA_BOOLEAN.withName("inp_vision"), JAVA_BOOLEAN.withName("inp_audio"), JAVA_BOOLEAN.withName("gen_audio"))
            .withName("mtmd_caps");
    
    public static final MethodHandle mtmd_default_marker = bind("mtmd_default_marker", FunctionDescriptor.of(ADDRESS));
    public static final MethodHandle mtmd_context_params_default = bind("mtmd_context_params_default", FunctionDescriptor.of(CONTEXT_PARAMS));
    public static final MethodHandle mtmd_init_from_file = bind("mtmd_init_from_file",
            FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, CONTEXT_PARAMS));
    public static final MethodHandle mtmd_free = bind("mtmd_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_decode_use_mrope = bind("mtmd_decode_use_mrope", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_support_vision = bind("mtmd_support_vision", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_support_audio = bind("mtmd_support_audio", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_get_audio_sample_rate = bind("mtmd_get_audio_sample_rate", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_get_marker = bind("mtmd_get_marker", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_get_cap_from_file = bind("mtmd_get_cap_from_file", FunctionDescriptor.of(CAPS, ADDRESS));
    
    public static final MethodHandle mtmd_bitmap_init = bind("mtmd_bitmap_init", FunctionDescriptor.of(ADDRESS, JAVA_INT, JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_bitmap_init_from_audio = bind("mtmd_bitmap_init_from_audio",
            FunctionDescriptor.of(ADDRESS, JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_bitmap_get_nx = bind("mtmd_bitmap_get_nx", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_bitmap_get_ny = bind("mtmd_bitmap_get_ny", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_bitmap_get_data = bind("mtmd_bitmap_get_data", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_bitmap_get_n_bytes = bind("mtmd_bitmap_get_n_bytes", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_bitmap_is_audio = bind("mtmd_bitmap_is_audio", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_bitmap_free = bind("mtmd_bitmap_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_bitmap_get_id = bind("mtmd_bitmap_get_id", FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_bitmap_set_id = bind("mtmd_bitmap_set_id", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
    
    public static final MethodHandle mtmd_input_chunks_init = bind("mtmd_input_chunks_init", FunctionDescriptor.of(ADDRESS));
    public static final MethodHandle mtmd_input_chunks_size = bind("mtmd_input_chunks_size", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_input_chunks_get = bind("mtmd_input_chunks_get", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle mtmd_input_chunks_free = bind("mtmd_input_chunks_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_input_chunk_get_type = bind("mtmd_input_chunk_get_type", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_input_chunk_get_tokens_text = bind("mtmd_input_chunk_get_tokens_text",
            FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_input_chunk_get_n_tokens = bind("mtmd_input_chunk_get_n_tokens", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_input_chunk_get_n_pos = bind("mtmd_input_chunk_get_n_pos", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_input_chunk_get_id = bind("mtmd_input_chunk_get_id", FunctionDescriptor.of(ADDRESS, ADDRESS));
    
    public static final MethodHandle mtmd_tokenize = bind("mtmd_tokenize",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle mtmd_encode_chunk = bind("mtmd_encode_chunk", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_get_output_embd = bind("mtmd_get_output_embd", FunctionDescriptor.of(ADDRESS, ADDRESS));
    
    public static final MethodHandle mtmd_helper_init_opt_default = bind("mtmd_helper_init_opt_default", FunctionDescriptor.of(HELPER_INIT_OPT));
    public static final MethodHandle mtmd_helper_bitmap_init_from_file = bind("mtmd_helper_bitmap_init_from_file",
            FunctionDescriptor.of(BITMAP_WRAPPER, ADDRESS, ADDRESS, JAVA_BOOLEAN, HELPER_INIT_OPT));
    public static final MethodHandle mtmd_helper_bitmap_init_from_buf = bind("mtmd_helper_bitmap_init_from_buf",
            FunctionDescriptor.of(BITMAP_WRAPPER, ADDRESS, ADDRESS, JAVA_LONG, JAVA_BOOLEAN, HELPER_INIT_OPT));
    public static final MethodHandle mtmd_helper_video_free = bind("mtmd_helper_video_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_helper_get_capabilities = bind("mtmd_helper_get_capabilities",
            FunctionDescriptor.of(HELPER_CAP, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_get_media_meta = bind("mtmd_helper_get_media_meta",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, HELPER_INIT_OPT, ADDRESS));
    public static final MethodHandle mtmd_helper_get_n_tokens = bind("mtmd_helper_get_n_tokens", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_helper_get_n_pos = bind("mtmd_helper_get_n_pos", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_helper_eval_chunks = bind("mtmd_helper_eval_chunks",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_BOOLEAN, ADDRESS));
    
    static {
        // Send libmtmd's messages through the same logger as llama.cpp's
        MemorySegment logger = LlamaBindings.logStub();
        if (LOOKUP != null && logger != null) {
            try {
                bind("mtmd_helper_log_set", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS)).invokeExact(logger, MemorySegment.NULL);
            } catch (Throwable t) {
                System.err.println("[WARN] Failed to install the libmtmd logger: " + t);
            }
        }
    }
    
    private MtmdBindings() {}
    
    /** mtmd_audio_stream_params */
    public static final StructLayout AUDIO_STREAM_PARAMS = MemoryLayout.structLayout(
            JAVA_INT.withName("step_ms"), MemoryLayout.paddingLayout(4), ADDRESS.withName("prompt"), JAVA_LONG.withName("n_prompt"))
            .withName("mtmd_audio_stream_params");
    
    /** llama_logit_bias */
    public static final StructLayout LOGIT_BIAS = MemoryLayout.structLayout(JAVA_INT.withName("token"), JAVA_FLOAT.withName("bias"))
            .withName("llama_logit_bias");
    
    // Live audio input, from b13741
    public static final MethodHandle mtmd_support_audio_stream = bind("mtmd_support_audio_stream", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_audio_stream_params_default = bind("mtmd_audio_stream_params_default",
            FunctionDescriptor.of(AUDIO_STREAM_PARAMS));
    public static final MethodHandle mtmd_audio_stream_init = bind("mtmd_audio_stream_init",
            FunctionDescriptor.of(ADDRESS, ADDRESS, AUDIO_STREAM_PARAMS));
    public static final MethodHandle mtmd_audio_stream_free = bind("mtmd_audio_stream_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_audio_stream_push = bind("mtmd_audio_stream_push",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle mtmd_audio_stream_flush = bind("mtmd_audio_stream_flush",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_BOOLEAN));
    public static final MethodHandle mtmd_audio_stream_step = bind("mtmd_audio_stream_step",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    public static final MethodHandle mtmd_audio_stream_get_output_embd = bind("mtmd_audio_stream_get_output_embd",
            FunctionDescriptor.of(ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_audio_stream_is_seq_start = bind("mtmd_audio_stream_is_seq_start",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_audio_stream_get_n_rows = bind("mtmd_audio_stream_get_n_rows",
            FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_audio_stream_get_n_rows_flushed = bind("mtmd_audio_stream_get_n_rows_flushed",
            FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    public static final MethodHandle mtmd_helper_audio_stream_get_logit_bias = bind("mtmd_helper_audio_stream_get_logit_bias",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle mtmd_helper_resampler_init = bind("mtmd_helper_resampler_init",
            FunctionDescriptor.of(ADDRESS, JAVA_INT, JAVA_INT));
    public static final MethodHandle mtmd_helper_resampler_free = bind("mtmd_helper_resampler_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_helper_resampler_process = bind("mtmd_helper_resampler_process",
            FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
    
    /** @return whether libmtmd could be loaded */
    public static boolean isAvailable() {
        return PROBLEM == null;
    }
    
    /** @throws UnsupportedOperationException if libmtmd could not be loaded, with the reason */
    public static void require() {
        if (PROBLEM != null) throw new UnsupportedOperationException(PROBLEM);
    }
    
    private static SymbolLookup open() {
        String path = System.getenv("LLAMA_MTMD_PATH");
        if (path != null) return SymbolLookup.libraryLookup(Path.of(path), Arena.global());
        
        Path directory = LlamaLoader.directory();
        if (directory != null) {
            for (String name : candidates()) {
                Path file = directory.resolve(name);
                if (Files.exists(file)) return SymbolLookup.libraryLookup(file, Arena.global());
            }
        }
        return SymbolLookup.libraryLookup(System.mapLibraryName("mtmd"), Arena.global());
    }
    
    private static List<String> candidates() {
        List<String> names = new ArrayList<>(List.of(System.mapLibraryName("mtmd")));
        // Linux and macOS builds name the file with its version
        for (int version = 0; version <= 3; version++) {
            names.add("libmtmd.so." + version);
            names.add("libmtmd." + version + ".dylib");
        }
        return names;
    }
    
    private static VarHandle field(String name) {
        return CONTEXT_PARAMS.varHandle(groupElement(name));
    }
    
    private static MethodHandle bind(String function, FunctionDescriptor descriptor) {
        MemorySegment address = LOOKUP == null ? null : LOOKUP.find(function).orElse(null);
        if (address != null) return LINKER.downcallHandle(address, descriptor);
        String problem = PROBLEM != null ? PROBLEM : "The loaded libmtmd has no " + function;
        // Same type as the real handle, so callers need no special case
        var type = LINKER.downcallHandle(descriptor).type().dropParameterTypes(0, 1);
        return MethodHandles.foldArguments(MethodHandles.empty(type),
                MethodHandles.insertArguments(THROW, 0, problem));
    }
    
    private static void unsupported(String problem) {
        throw new UnsupportedOperationException(problem);
    }
    
    // Speech output, from b13741: llama.cpp's audio generation helper
    
    /** mtmd_gen_audio_info */
    public static final StructLayout GEN_AUDIO_INFO = MemoryLayout.structLayout(
            JAVA_INT.withName("type"), JAVA_INT.withName("sample_rate"), JAVA_INT.withName("n_channels"), MemoryLayout.paddingLayout(4),
            ADDRESS.withName("model_variant"), JAVA_INT.withName("n_voices"), MemoryLayout.paddingLayout(4)).withName("mtmd_gen_audio_info");
    
    /** mtmd_helper_gen_audio_inp, as b13741 lays it out; LlamaFFM writes over the build's own defaults */
    public static final StructLayout GEN_AUDIO_INPUT = MemoryLayout.structLayout(
            JAVA_BOOLEAN.withName("stream"), MemoryLayout.paddingLayout(3), JAVA_INT.withName("seq_id"),
            ADDRESS.withName("prompt"), JAVA_LONG.withName("prompt_len"),
            JAVA_INT.withName("n_past"), JAVA_INT.withName("out_mode"),
            ADDRESS.withName("speaker_ref"), ADDRESS.withName("speaker_ref_text"), ADDRESS.withName("lang"),
            JAVA_INT.withName("top_k"), JAVA_FLOAT.withName("top_p"), JAVA_FLOAT.withName("temp"), JAVA_INT.withName("seed"),
            JAVA_FLOAT.withName("speed"), JAVA_FLOAT.withName("loudness"), JAVA_FLOAT.withName("cfg_scale"), JAVA_INT.withName("flow_steps"),
            JAVA_INT.withName("out_type"), MemoryLayout.paddingLayout(4)).withName("mtmd_helper_gen_audio_inp");
    
    public static final VarHandle GEN_STREAM = genField("stream");
    public static final VarHandle GEN_SEQ_ID = genField("seq_id");
    public static final VarHandle GEN_PROMPT = genField("prompt");
    public static final VarHandle GEN_PROMPT_LEN = genField("prompt_len");
    public static final VarHandle GEN_SPEAKER_REF = genField("speaker_ref");
    public static final VarHandle GEN_SPEAKER_REF_TEXT = genField("speaker_ref_text");
    public static final VarHandle GEN_LANG = genField("lang");
    public static final VarHandle GEN_TOP_K = genField("top_k");
    public static final VarHandle GEN_TOP_P = genField("top_p");
    public static final VarHandle GEN_TEMP = genField("temp");
    public static final VarHandle GEN_SEED = genField("seed");
    public static final VarHandle GEN_SPEED = genField("speed");
    public static final VarHandle GEN_LOUDNESS = genField("loudness");
    public static final VarHandle GEN_CFG_SCALE = genField("cfg_scale");
    public static final VarHandle GEN_FLOW_STEPS = genField("flow_steps");
    public static final VarHandle GEN_OUT_TYPE = genField("out_type");
    
    private static VarHandle genField(String name) {
        return GEN_AUDIO_INPUT.varHandle(groupElement(name));
    }
    
    public static final MethodHandle mtmd_gen_audio_get_info = bind("mtmd_gen_audio_get_info", FunctionDescriptor.of(GEN_AUDIO_INFO, ADDRESS));
    public static final MethodHandle mtmd_gen_audio_voice_name = bind("mtmd_gen_audio_voice_name", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
    public static final MethodHandle mtmd_gen_audio_get_voice = bind("mtmd_gen_audio_get_voice", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_gen_audio_g2p = bind("mtmd_gen_audio_g2p", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
    public static final MethodHandle mtmd_helper_gen_audio_inp_default = bind("mtmd_helper_gen_audio_inp_default", FunctionDescriptor.of(GEN_AUDIO_INPUT));
    public static final MethodHandle mtmd_helper_gen_audio_init = bind("mtmd_helper_gen_audio_init", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_free = bind("mtmd_helper_gen_audio_free", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_reset = bind("mtmd_helper_gen_audio_reset", FunctionDescriptor.ofVoid(ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_max_frames = bind("mtmd_helper_gen_audio_max_frames", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_set_input = bind("mtmd_helper_gen_audio_set_input", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_step_prompt = bind("mtmd_helper_gen_audio_step_prompt", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    public static final MethodHandle mtmd_helper_gen_audio_step_gen = bind("mtmd_helper_gen_audio_step_gen",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_next_is_text = bind("mtmd_helper_gen_audio_next_is_text", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_get_logit_bias = bind("mtmd_helper_gen_audio_get_logit_bias", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_get_output = bind("mtmd_helper_gen_audio_get_output",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
    public static final MethodHandle mtmd_helper_gen_audio_flush = bind("mtmd_helper_gen_audio_flush", FunctionDescriptor.of(JAVA_INT, ADDRESS));
}
