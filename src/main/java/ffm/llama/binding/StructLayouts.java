package ffm.llama.binding;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Finds the layouts of llama.cpp's parameter structs in the loaded library.
 * <p>
 * llama.cpp passes these structs by value and changes them between builds without a version marker.
 * A wrong layout makes the library read the wrong fields, which shows up as crashes or silently wrong
 * settings. So a layout is only used if the library's own default values fit it. The layouts come from
 * <ol>
 *   <li>the <code>llama.h</code> that the environment variable <code>LLAMA_HEADER_PATH</code> names,</li>
 *   <li>the <code>llama.h</code> next to the library, where llama.cpp's build and install put it,</li>
 *   <li>the builds that LlamaFFM knows, in <code>known-structs.h</code>.</li>
 * </ol>
 *
 * @param header The llama.h that belongs to the library, or null if the library is a known build without one
 */
record StructLayouts(StructLayout model, StructLayout context, LlamaHeader header) {
    
    static final String HEADER_PATH_ENV = "LLAMA_HEADER_PATH";
    private static final String MODEL = "llama_model_params";
    private static final String CONTEXT = "llama_context_params";
    
    /** Larger than any version of the structs, so a bigger native struct cannot overflow the buffer. */
    private static final long PROBE_SIZE = 4096;
    private static final byte SENTINEL = (byte) 0xA5;
    
    /** Default values that all known builds share. A field that a build lacks is not checked. */
    private static final Map<String, Integer> DEFAULTS = Map.ofEntries(
            // llama_model_params
            Map.entry("n_gpu_layers", -1),
            Map.entry("split_mode", 1),
            Map.entry("load_mode", -1),
            Map.entry("lazy_mode", 1),
            Map.entry("vocab_only", 0),
            Map.entry("use_extra_bufts", 1),
            Map.entry("no_host", 0),
            Map.entry("load_mtp", 0),
            // llama_context_params
            Map.entry("n_ctx", 512),
            Map.entry("n_batch", 2048),
            Map.entry("pooling_type", -1),
            Map.entry("flash_attn_type", -1),
            Map.entry("type_k", 1),
            Map.entry("type_v", 1),
            Map.entry("embeddings", 0),
            Map.entry("offload_kqv", 1),
            Map.entry("op_offload", 1),
            Map.entry("swa_full", 1)
    );
    
    /** A struct layout, and what is wrong with it for the loaded library (null = nothing) */
    record Candidate(StructLayout layout, String problem) {}
    
    /**
     * @param directory The directory of the library, or null if it is not known
     * @throws IllegalStateException if no layout fits the library
     */
    static StructLayouts find(Linker linker, SymbolLookup lookup, Path directory) throws Throwable {
        if (lookup.find("llama_version").isEmpty()) {
            throw new IllegalStateException("The loaded llama library is older than build b10398, the oldest that LlamaFFM supports."
                    + " Use a newer build, or unset LLAMA_LIB_PATH to use the one in the LlamaFFM jar, if it has one for this platform.");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment model = defaults(linker, lookup, arena, MODEL);
            MemorySegment context = defaults(linker, lookup, arena, CONTEXT);
            String explicit = System.getenv(HEADER_PATH_ENV);
            if (explicit != null) return fromHeader(read(Path.of(explicit)), model, context);
            return choose(headerNear(directory).map(StructLayouts::read).orElse(null), model, context);
        }
    }
    
    /** The user says that this header belongs to the library, so it has to fit */
    static StructLayouts fromHeader(LlamaHeader header, MemorySegment model, MemorySegment context) {
        return new StructLayouts(required(header, MODEL, model), required(header, CONTEXT, context), header);
    }
    
    private static StructLayout required(LlamaHeader header, String struct, MemorySegment defaults) {
        Candidate candidate = candidate(header, struct, defaults);
        if (candidate.problem == null) return candidate.layout;
        throw new IllegalStateException(header.source + " does not fit the loaded llama library: " + candidate.problem
                + ". Set " + HEADER_PATH_ENV + " to the include/llama.h of the same llama.cpp build as the library.");
    }
    
    static StructLayouts choose(LlamaHeader near, MemorySegment model, MemorySegment context) {
        Candidate knownModel = known(MODEL, model);
        Candidate knownContext = known(CONTEXT, context);
        boolean isKnown = knownModel.problem == null && knownContext.problem == null;
        
        String nearProblem = "";
        if (near != null) {
            Candidate nearModel = candidate(near, MODEL, model);
            Candidate nearContext = candidate(near, CONTEXT, context);
            if (nearModel.problem == null && nearContext.problem == null) {
                // One of the two is wrong, for example because the source was updated after the library was built
                if (isKnown && !(agree(nearModel.layout, knownModel.layout) && agree(nearContext.layout, knownContext.layout))) {
                    throw new IllegalStateException(near.source + " may belong to another build than the loaded llama library next to it."
                            + " Rebuild llama.cpp, or set " + HEADER_PATH_ENV + " to the include/llama.h that the library was built from.");
                }
                return new StructLayouts(nearModel.layout, nearContext.layout, near);
            }
            nearProblem = " " + near.source + " does not fit it either: "
                    + (nearModel.problem != null ? nearModel.problem : nearContext.problem) + ".";
        }
        if (isKnown) return new StructLayouts(knownModel.layout, knownContext.layout, null);
        throw new IllegalStateException("LlamaFFM does not know the loaded llama library: "
                + (knownModel.problem != null ? knownModel.problem : knownContext.problem) + "." + nearProblem
                + " If it is a newer build of llama.cpp, set " + HEADER_PATH_ENV + " to that build's include/llama.h.");
    }
    
    /** Find the known layout that fits, or say why the newest does not */
    static Candidate known(String struct, MemorySegment defaults) {
        Candidate found = null;
        String problem = null;
        for (LlamaHeader version : knownVersions(struct)) {
            Candidate candidate = candidate(version, struct, defaults);
            if (candidate.problem == null) candidate = new Candidate(candidate.layout, unexpectedDefault(candidate.layout, defaults));
            problem = candidate.problem;
            if (problem != null) continue;
            // Two versions can look the same if one has padding where the other has a field that is 0.
            // That is safe as long as all fields that both have are in the same place.
            if (found != null && !agree(found.layout, candidate.layout)) {
                return new Candidate(null, "struct " + struct + " fits more than one build");
            }
            found = candidate;
        }
        return found != null ? found : new Candidate(null, problem);
    }
    
    static List<LlamaHeader> knownVersions(String struct) {
        String text;
        try (InputStream in = StructLayouts.class.getResourceAsStream("known-structs.h")) {
            text = new String(Objects.requireNonNull(in, "known-structs.h is missing").readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        List<LlamaHeader> versions = new ArrayList<>();
        Matcher m = Pattern.compile("^// since (b\\d+)[^\\n]*\\n(struct " + struct + " \\{.*?^};)", Pattern.DOTALL | Pattern.MULTILINE)
                .matcher(text.replace("\r\n", "\n"));
        while (m.find()) versions.add(new LlamaHeader("build " + m.group(1), m.group(2)));
        return versions;
    }
    
    /** Whether all fields that both structs have are in the same place and of the same type */
    static boolean agree(StructLayout a, StructLayout b) {
        Map<String, Long> offsets = new HashMap<>();
        Map<String, ValueLayout> types = new HashMap<>();
        forEachField(a, (field, offset) -> {
            offsets.put(field.name().orElseThrow(), offset);
            types.put(field.name().orElseThrow(), field);
        });
        boolean[] same = {true};
        forEachField(b, (field, offset) -> {
            String name = field.name().orElseThrow();
            if (offsets.containsKey(name)) {
                same[0] &= offsets.get(name) == offset && LlamaHeader.sameKind(types.get(name), field);
            }
        });
        return same[0];
    }
    
    /**
     * Check the structs that LlamaFFM has fixed layouts for, because all supported builds share them,
     * against the library's llama.h
     */
    void requireUnchanged(StructLayout... layouts) {
        if (header == null) return;
        for (StructLayout expected : layouts) {
            String name = expected.name().orElseThrow();
            StructLayout actual = header.struct(name);
            // llama_perf_context_data only gets longer, and older builds fill the first part of it
            boolean sameSize = actual.byteSize() == expected.byteSize()
                    || name.equals("llama_perf_context_data") && actual.byteSize() < expected.byteSize();
            if (!sameSize || !agree(actual, expected)) {
                throw new IllegalStateException("The loaded llama library has a different struct " + name + ", according to "
                        + header.source + ". It needs a newer version of LlamaFFM.");
            }
        }
    }
    
    private static Candidate candidate(LlamaHeader header, String struct, MemorySegment defaults) {
        try {
            StructLayout layout = header.struct(struct);
            return new Candidate(layout, implausible(layout, defaults));
        } catch (IllegalArgumentException e) {
            return new Candidate(null, e.getMessage());
        }
    }
    
    /** Check the size of the struct, and that the default of every field makes sense for its type */
    private static String implausible(StructLayout layout, MemorySegment defaults) {
        String struct = "struct " + layout.name().orElseThrow();
        for (long i = layout.byteSize(); i < defaults.byteSize(); i++) {
            if (defaults.get(ValueLayout.JAVA_BYTE, i) != SENTINEL) {
                return struct + " is larger than " + layout.byteSize() + " bytes";
            }
        }
        String[] problem = {null};
        forEachField(layout, (field, offset) -> {
            boolean sensible = switch (field) {
                case AddressLayout ignored -> defaults.get(ValueLayout.JAVA_LONG, offset) == 0;
                case ValueLayout.OfByte type -> (defaults.get(type, offset) & 0xFE) == 0;
                case ValueLayout.OfInt type -> defaults.get(type, offset) >= -1 && defaults.get(type, offset) <= 1 << 24;
                case ValueLayout.OfLong type -> defaults.get(type, offset) >= -1 && defaults.get(type, offset) <= 1L << 40;
                case ValueLayout.OfFloat type -> isSensible(defaults.get(type, offset));
                case ValueLayout.OfDouble type -> isSensible(defaults.get(type, offset));
                default -> false;
            };
            if (!sensible && problem[0] == null) {
                problem[0] = "the default " + field.name().orElseThrow() + " of " + struct + " makes no sense";
            }
        });
        return problem[0];
    }
    
    /** An integer read as a floating point number is tiny, and the sentinel is too */
    private static boolean isSensible(double value) {
        return value == 0 || Math.abs(value) > 1e-9 && Math.abs(value) < 1e9;
    }
    
    private static String unexpectedDefault(StructLayout layout, MemorySegment defaults) {
        String[] problem = {null};
        forEachField(layout, (field, offset) -> {
            Integer expected = DEFAULTS.get(field.name().orElseThrow());
            if (expected == null) return;
            int actual = field.byteSize() == 1
                    ? defaults.get(ValueLayout.JAVA_BYTE, offset)
                    : defaults.get(ValueLayout.JAVA_INT, offset);
            if (actual != expected) {
                problem[0] = "the default " + field.name().orElseThrow() + " of struct " + layout.name().orElseThrow()
                        + " is " + actual + ", expected " + expected;
            }
        });
        return problem[0];
    }
    
    private interface FieldVisitor {
        void visit(ValueLayout field, long offset);
    }
    
    private static void forEachField(StructLayout layout, FieldVisitor visitor) {
        long offset = 0;
        for (MemoryLayout member : layout.memberLayouts()) {
            if (member instanceof ValueLayout field) visitor.visit(field, offset);
            offset += member.byteSize();
        }
    }
    
    /** Get the library's default values, followed by sentinel bytes where the struct ends */
    private static MemorySegment defaults(Linker linker, SymbolLookup lookup, Arena arena, String struct) throws Throwable {
        // Any struct above 16 bytes is written to memory that the caller provides, whatever its fields are
        StructLayout anySize = MemoryLayout.structLayout(MemoryLayout.sequenceLayout(PROBE_SIZE / 8, ValueLayout.JAVA_LONG));
        MethodHandle function = linker.downcallHandle(
                lookup.find(struct.replace("_params", "_default_params")).orElseThrow(), FunctionDescriptor.of(anySize));
        MemorySegment probe = arena.allocate(anySize);
        probe.fill(SENTINEL);
        MemorySegment ignored = (MemorySegment) function.invoke((SegmentAllocator) (size, alignment) -> probe);
        return probe;
    }
    
    /** llama.cpp has the header in include/, and builds the library in build/bin/ or build/bin/Release/ */
    static Optional<Path> headerNear(Path directory) {
        if (directory == null) return Optional.empty();
        return List.of("llama.h", "../include/llama.h", "../../include/llama.h", "../../../include/llama.h").stream()
                .map(path -> directory.resolve(path).normalize())
                .filter(Files::isRegularFile)
                .findFirst();
    }
    
    private static LlamaHeader read(Path header) {
        try {
            return new LlamaHeader(header.toString(), Files.readString(header));
        } catch (IOException e) {
            throw new IllegalStateException("Cannot read " + header, e);
        }
    }
}
