package ffm.llama.binding;

import java.lang.foreign.*;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reads the structs and functions that a <code>llama.h</code> declares, so that LlamaFFM can use a
 * llama.cpp build it does not know.
 * <p>
 * This is not a C parser. It reads the plain style that llama.h is written in, and throws an
 * {@link IllegalArgumentException} for anything else, because a wrong guess would corrupt memory.
 */
final class LlamaHeader {
    
    private static final Map<String, ValueLayout> TYPES = Map.ofEntries(
            Map.entry("bool", ValueLayout.JAVA_BYTE),
            Map.entry("char", ValueLayout.JAVA_BYTE),
            Map.entry("int8_t", ValueLayout.JAVA_BYTE),
            Map.entry("uint8_t", ValueLayout.JAVA_BYTE),
            Map.entry("int", ValueLayout.JAVA_INT),
            Map.entry("int32_t", ValueLayout.JAVA_INT),
            Map.entry("uint32_t", ValueLayout.JAVA_INT),
            Map.entry("int64_t", ValueLayout.JAVA_LONG),
            Map.entry("uint64_t", ValueLayout.JAVA_LONG),
            Map.entry("size_t", ValueLayout.JAVA_LONG),
            Map.entry("float", ValueLayout.JAVA_FLOAT),
            Map.entry("double", ValueLayout.JAVA_DOUBLE),
            // Pointers. known-structs.h has no typedefs, and the others are in the headers of ggml
            Map.entry("llama_progress_callback", ValueLayout.ADDRESS),
            Map.entry("ggml_backend_sched_eval_callback", ValueLayout.ADDRESS),
            Map.entry("ggml_abort_callback", ValueLayout.ADDRESS),
            Map.entry("ggml_log_callback", ValueLayout.ADDRESS),
            Map.entry("ggml_backend_buffer_type_t", ValueLayout.ADDRESS),
            Map.entry("ggml_backend_dev_t", ValueLayout.ADDRESS),
            Map.entry("ggml_threadpool_t", ValueLayout.ADDRESS),
            Map.entry("ggml_opt_dataset_t", ValueLayout.ADDRESS),
            Map.entry("ggml_opt_result_t", ValueLayout.ADDRESS),
            Map.entry("ggml_opt_epoch_callback", ValueLayout.ADDRESS)
    );
    
    private static final Pattern COMMENT = Pattern.compile("/\\*.*?\\*/|//[^\\n]*", Pattern.DOTALL);
    private static final Pattern TYPEDEF = Pattern.compile("\\btypedef\\s+([^;{}()]+?)\\b(\\w+)\\s*;");
    private static final Pattern FUNCTION_POINTER_TYPEDEF = Pattern.compile("\\btypedef\\s+[^;{}()]+\\(\\s*\\*\\s*(\\w+)\\s*\\)");
    private static final Pattern DECLARATION = Pattern.compile("([^;]*?)\\b(\\w+)");
    
    /** Where the text came from, for messages */
    final String source;
    private final String text;
    private final Map<String, ValueLayout> typedefs = new HashMap<>();
    
    LlamaHeader(String source, String header) {
        this.source = source;
        this.text = COMMENT.matcher(header).replaceAll(" ");
        for (Matcher m = FUNCTION_POINTER_TYPEDEF.matcher(text); m.find(); ) typedefs.put(m.group(1), ValueLayout.ADDRESS);
        for (Matcher m = TYPEDEF.matcher(text); m.find(); ) {
            Optional<ValueLayout> type = typeOf(m.group(1));
            if (type.isPresent()) typedefs.put(m.group(2), type.get());
        }
    }
    
    /**
     * Get the layout of a struct, with the padding that C compilers add
     */
    StructLayout struct(String name) {
        Matcher m = Pattern.compile("\\bstruct\\s+" + name + "\\s*\\{([^{}]*)}").matcher(text);
        if (!m.find()) throw new IllegalArgumentException(source + " has no struct " + name + " that LlamaFFM can read");
        String body = m.group(1);
        if (body.contains("#")) throw new IllegalArgumentException("struct " + name + " in " + source + " depends on the build settings");
        
        List<MemoryLayout> members = new ArrayList<>();
        long size = 0;
        long alignment = 1;
        for (String declaration : body.split(";")) {
            if (declaration.isBlank()) continue;
            Matcher field = DECLARATION.matcher(declaration.strip());
            Optional<ValueLayout> type = field.matches() ? typeOf(field.group(1)) : Optional.empty();
            if (type.isEmpty()) {
                throw new IllegalArgumentException("cannot read the field '" + oneLine(declaration)
                        + "' of struct " + name + " in " + source);
            }
            long width = type.get().byteSize();
            long padding = (width - size % width) % width;
            if (padding > 0) members.add(MemoryLayout.paddingLayout(padding));
            members.add(type.get().withName(field.group(2)));
            size += padding + width;
            alignment = Math.max(alignment, width);
        }
        long padding = (alignment - size % alignment) % alignment;
        if (padding > 0) members.add(MemoryLayout.paddingLayout(padding));
        return MemoryLayout.structLayout(members.toArray(MemoryLayout[]::new)).withName(name);
    }
    
    /**
     * Check that a function is declared with the arguments and the result that LlamaFFM uses
     *
     * @return what is different, or empty if it matches
     */
    Optional<String> difference(String function, FunctionDescriptor expected) {
        Matcher m = Pattern.compile("\\bLLAMA_API\\s+([\\w\\s*]+?)\\b" + function + "\\s*\\(([^()]*)\\)").matcher(text);
        if (!m.find()) return Optional.of(source + " does not declare it");
        
        List<String> parameters = new ArrayList<>();
        for (String parameter : m.group(2).split(",")) {
            if (!parameter.isBlank() && !parameter.strip().equals("void")) parameters.add(parameter.strip());
        }
        boolean same = parameters.size() == expected.argumentLayouts().size();
        for (int i = 0; same && i < parameters.size(); i++) {
            MemoryLayout wanted = expected.argumentLayouts().get(i);
            Matcher named = DECLARATION.matcher(parameters.get(i));
            // The name of a parameter is optional
            same = isType(parameters.get(i), wanted) || named.matches() && isType(named.group(1), wanted);
        }
        String result = m.group(1).strip();
        same = same && (expected.returnLayout().isEmpty() ? result.equals("void") : isType(result, expected.returnLayout().get()));
        return same ? Optional.empty() : Optional.of(source + " declares it as '" + oneLine(m.group()) + "'");
    }
    
    private boolean isType(String type, MemoryLayout wanted) {
        if (wanted instanceof StructLayout struct) {
            return !type.contains("*") && words(type).equals(List.of(struct.name().orElseThrow()));
        }
        return typeOf(type).filter(actual -> sameKind(actual, (ValueLayout) wanted)).isPresent();
    }
    
    /** Whether C passes and stores both in the same way */
    static boolean sameKind(ValueLayout a, ValueLayout b) {
        return kind(a) == kind(b);
    }
    
    private static Class<?> kind(ValueLayout layout) {
        return layout.carrier() == boolean.class ? byte.class : layout.carrier();
    }
    
    private Optional<ValueLayout> typeOf(String type) {
        if (type.contains("*")) return Optional.of(ValueLayout.ADDRESS);
        if (Pattern.compile("\\benum\\s+\\w+").matcher(type).find()) return Optional.of(ValueLayout.JAVA_INT);
        List<String> words = words(type);
        if (words.size() != 1) return Optional.empty();
        return Optional.ofNullable(TYPES.getOrDefault(words.getFirst(), typedefs.get(words.getFirst())));
    }
    
    private static List<String> words(String type) {
        List<String> words = new ArrayList<>(List.of(type.strip().split("\\s+")));
        words.removeAll(List.of("const", "struct", ""));
        return words;
    }
    
    private static String oneLine(String text) {
        return text.strip().replaceAll("\\s+", " ");
    }
}
