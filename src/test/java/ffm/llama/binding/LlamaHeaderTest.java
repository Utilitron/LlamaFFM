package ffm.llama.binding;

import org.junit.jupiter.api.Test;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class LlamaHeaderTest {
    
    private static final LlamaHeader HEADER = new LlamaHeader("test header", """
            typedef int32_t llama_token;
            typedef struct llama_memory_i * llama_memory_t;
            typedef bool (*llama_progress_callback)(float progress, void * user_data);
            /* struct llama_mixed { int wrong; }; */
            struct llama_mixed {
                bool flag;      // a flag; with a semicolon
                size_t size;
                enum llama_kind kind;
                const char * name;
                llama_progress_callback callback;
                llama_token token;
            };
            struct llama_unknown { some_type field; };
            struct llama_array { int32_t values[4]; };
            struct llama_optional {
            #ifdef EXTRA
                int32_t extra;
            #endif
                int32_t field;
            };
            LLAMA_API int32_t llama_plain(const struct llama_model * model, llama_token token, bool);
            LLAMA_API void llama_nothing(void);
            DEPRECATED(LLAMA_API llama_memory_t llama_old(struct llama_mixed mixed, float p),
                    "use llama_new() instead");
            """);
    
    @Test
    void structHasThePaddingOfC() {
        StructLayout layout = HEADER.struct("llama_mixed");
        assertEquals(48, layout.byteSize());
        assertEquals(0, offset(layout, "flag"));
        assertEquals(8, offset(layout, "size"));
        assertEquals(16, offset(layout, "kind"));
        assertEquals(24, offset(layout, "name"));
        assertEquals(32, offset(layout, "callback"));
        assertEquals(40, offset(layout, "token"));
    }
    
    private static long offset(StructLayout layout, String field) {
        return layout.byteOffset(MemoryLayout.PathElement.groupElement(field));
    }
    
    @Test
    void refusesWhatItCannotRead() {
        for (String struct : new String[]{"llama_unknown", "llama_array", "llama_optional", "llama_missing"}) {
            assertThrows(IllegalArgumentException.class, () -> HEADER.struct(struct), struct);
        }
    }
    
    @Test
    void acceptsMatchingFunctions() {
        assertEquals(Optional.empty(), HEADER.difference("llama_plain", FunctionDescriptor.of(ValueLayout.JAVA_INT,
                ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_BOOLEAN)));
        assertEquals(Optional.empty(), HEADER.difference("llama_nothing", FunctionDescriptor.ofVoid()));
        assertEquals(Optional.empty(), HEADER.difference("llama_old", FunctionDescriptor.of(ValueLayout.ADDRESS,
                HEADER.struct("llama_mixed"), ValueLayout.JAVA_FLOAT)));
    }
    
    @Test
    void reportsChangedFunctions() {
        assertTrue(HEADER.difference("llama_plain", FunctionDescriptor.of(ValueLayout.JAVA_INT,
                ValueLayout.ADDRESS, ValueLayout.JAVA_INT)).isPresent(), "one argument less");
        assertTrue(HEADER.difference("llama_plain", FunctionDescriptor.of(ValueLayout.JAVA_INT,
                ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_BOOLEAN)).isPresent(), "another type");
        assertTrue(HEADER.difference("llama_nothing", FunctionDescriptor.of(ValueLayout.JAVA_INT)).isPresent(), "a result");
        assertTrue(HEADER.difference("llama_gone", FunctionDescriptor.ofVoid()).isPresent(), "not declared");
    }
}
