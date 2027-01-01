package ffm.llama.binding;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemoryLayout;
import java.lang.foreign.StructLayout;

import static java.lang.foreign.ValueLayout.*;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class MtmdBindingsTest {
    
    private static final StructLayout STRUCT = MemoryLayout.structLayout(
            ADDRESS.withName("a"), JAVA_INT.withName("b"), JAVA_BOOLEAN.withName("c"), MemoryLayout.paddingLayout(3)).withName("s");
    
    @Test
    @DisplayName("A struct fits the bytes that end in its last field or its padding")
    void shouldFitWrittenSize() {
        assertTrue(MtmdBindings.fits(16, STRUCT));
        // The last field is false, which the probe cannot tell from padding
        assertTrue(MtmdBindings.fits(12, STRUCT));
        assertFalse(MtmdBindings.fits(8, STRUCT));
        assertFalse(MtmdBindings.fits(24, STRUCT));
    }
    
    @Test
    @DisplayName("The known structs match the loaded libmtmd")
    void shouldMatchLoadedBuild() {
        assumeTrue(MtmdBindings.isAvailable(), "libmtmd is not available");
        // Before b13576 the video and speech structs had fewer fields, which turns those features off
        assumeTrue(MtmdBindings.has("mtmd_helper_get_media_meta"), "libmtmd is older than b13576");
        assertNull(MtmdBindings.VIDEO_PROBLEM);
        assertNull(MtmdBindings.structProblem("mtmd_context_params_default", MtmdBindings.CONTEXT_PARAMS, "images"));
        assertNull(MtmdBindings.structProblem("mtmd_audio_stream_params_default", MtmdBindings.AUDIO_STREAM_PARAMS, "live audio"));
        assertNull(MtmdBindings.structProblem("mtmd_helper_gen_audio_inp_default", MtmdBindings.GEN_AUDIO_INPUT, "speech"));
        if (MtmdBindings.has("mtmd_helper_get_media_meta")) assertTrue(MtmdBindings.VIDEO_HAS_DECODER);
    }
    
    @Test
    @DisplayName("A struct of another size switches off its feature, with the reason")
    void shouldRefuseDifferentStruct() {
        assumeTrue(MtmdBindings.isAvailable(), "libmtmd is not available");
        String problem = MtmdBindings.structProblem("mtmd_context_params_default", STRUCT, "this test");
        assertNotNull(problem);
        assertTrue(problem.contains("struct s") && problem.contains("this test"), problem);
    }
}
