package ffm.llama.binding;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class StructLayoutsTest {
    
    private static final String MODEL = "llama_model_params";
    private static final String CONTEXT = "llama_context_params";
    private static final Map<String, Number> DEFAULTS = Map.ofEntries(
            Map.entry("n_gpu_layers", -1), Map.entry("split_mode", 1), Map.entry("load_mode", -1), Map.entry("lazy_mode", 1),
            Map.entry("use_extra_bufts", 1), Map.entry("n_ctx", 512), Map.entry("n_batch", 2048), Map.entry("n_ubatch", 512),
            Map.entry("n_threads", 4), Map.entry("n_threads_batch", 4), Map.entry("rope_scaling_type", -1),
            Map.entry("pooling_type", -1), Map.entry("attention_type", -1), Map.entry("flash_attn_type", -1),
            Map.entry("yarn_ext_factor", -1f), Map.entry("yarn_attn_factor", -1f), Map.entry("yarn_beta_fast", -1f),
            Map.entry("type_k", 1), Map.entry("type_v", 1), Map.entry("offload_kqv", 1), Map.entry("no_perf", 1),
            Map.entry("op_offload", 1), Map.entry("swa_full", 1));
    
    /** What a library with this struct returns, padding included */
    private static MemorySegment library(StructLayout layout) {
        MemorySegment memory = Arena.ofAuto().allocate(4096, 16);
        memory.fill((byte) 0xA5);
        memory.asSlice(0, layout.byteSize()).fill((byte) 0);
        long offset = 0;
        for (MemoryLayout member : layout.memberLayouts()) {
            Number value = member.name().map(DEFAULTS::get).orElse(null);
            if (value instanceof Float number) memory.set(ValueLayout.JAVA_FLOAT, offset, number);
            else if (value != null && member.byteSize() == 1) memory.set(ValueLayout.JAVA_BYTE, offset, value.byteValue());
            else if (value != null) memory.set(ValueLayout.JAVA_INT, offset, value.intValue());
            offset += member.byteSize();
        }
        return memory;
    }
    
    private static StructLayout newest(String struct) {
        return StructLayouts.knownVersions(struct).getLast().struct(struct);
    }
    
    /** The newest known structs, with a change to the text of the context struct */
    private static LlamaHeader header(String field, String replacement) {
        String model = "struct llama_model_params { " + fields(newest(MODEL)) + "};\n";
        String context = "struct llama_context_params { " + fields(newest(CONTEXT)) + "};\n";
        assertTrue(context.contains(field));
        return new LlamaHeader("test header", model + context.replace(field, replacement));
    }
    
    private static String fields(StructLayout layout) {
        StringBuilder text = new StringBuilder();
        for (MemoryLayout member : layout.memberLayouts()) {
            if (!(member instanceof ValueLayout field)) continue;
            text.append(switch (field.carrier().getSimpleName()) {
                case "MemorySegment" -> "void *";
                case "byte" -> "bool";
                case "long" -> "size_t";
                case "float" -> "float";
                default -> "int32_t";
            }).append(' ').append(field.name().orElseThrow()).append("; ");
        }
        return text.toString();
    }
    
    @Test
    void recognizesEveryKnownBuild() {
        for (String struct : List.of(MODEL, CONTEXT)) {
            assertTrue(StructLayouts.knownVersions(struct).size() >= 2, struct);
            for (LlamaHeader version : StructLayouts.knownVersions(struct)) {
                StructLayout actual = version.struct(struct);
                StructLayouts.Candidate found = StructLayouts.known(struct, library(actual));
                assertNull(found.problem(), version.source);
                assertTrue(StructLayouts.agree(actual, found.layout()), version.source);
                assertEquals(actual.byteSize(), found.layout().byteSize(), version.source);
                // Unused by LlamaFFM. b12347 has padding in its place, so the two cannot be told apart
                Set<String> names = names(actual);
                names.remove("defrag_thold");
                assertTrue(names(found.layout()).containsAll(names), version.source);
            }
        }
    }
    
    private static Set<String> names(StructLayout layout) {
        Set<String> names = new HashSet<>();
        layout.memberLayouts().forEach(member -> member.name().ifPresent(names::add));
        return names;
    }
    
    @Test
    void refusesAnUnknownBuildWithoutHeader() {
        LlamaHeader newer = header("size_t moe_cache_size;", "size_t moe_cache_size; size_t added;");
        IllegalStateException e = assertThrows(IllegalStateException.class, () -> StructLayouts.choose(null,
                library(newer.struct(MODEL)), library(newer.struct(CONTEXT))));
        assertTrue(e.getMessage().contains("LLAMA_HEADER_PATH"), e.getMessage());
    }
    
    @Test
    void readsAnUnknownBuildFromItsHeader() {
        LlamaHeader newer = header("size_t moe_cache_size;", "size_t added; size_t moe_cache_size;");
        MemorySegment model = library(newer.struct(MODEL));
        MemorySegment context = library(newer.struct(CONTEXT));
        assertEquals(newer.struct(CONTEXT), StructLayouts.choose(newer, model, context).context());
        assertEquals(newer.struct(CONTEXT), StructLayouts.fromHeader(newer, model, context).context());
    }
    
    @Test
    void refusesTheHeaderOfAnotherBuild() {
        LlamaHeader other = header("size_t moe_cache_size;", "size_t moe_cache_size; size_t added;");
        MemorySegment model = library(newest(MODEL));
        MemorySegment context = library(newest(CONTEXT));
        assertThrows(IllegalStateException.class, () -> StructLayouts.fromHeader(other, model, context));
        // Next to the library, it is only a hint
        assertNull(StructLayouts.choose(other, model, context).header());
    }
    
    @Test
    void refusesAHeaderThatMovesFieldsOfAKnownBuild() {
        LlamaHeader moved = header("int32_t n_seq_max; int32_t n_rs_seq;", "int32_t n_rs_seq; int32_t n_seq_max;");
        assertThrows(IllegalStateException.class, () -> StructLayouts.choose(moved,
                library(newest(MODEL)), library(newest(CONTEXT))));
    }
    
    @Test
    void findsTheHeaderOfABuildAndOfAnInstallation(@TempDir Path directory) throws IOException {
        Path header = directory.resolve("include/llama.h");
        Files.createDirectories(header.getParent());
        Files.createFile(header);
        for (String library : List.of("lib", "build/bin", "build/bin/Release")) {
            assertEquals(header, StructLayouts.headerNear(Files.createDirectories(directory.resolve(library))).orElseThrow(), library);
        }
        assertTrue(StructLayouts.headerNear(null).isEmpty());
    }
}
