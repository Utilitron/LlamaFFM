package ffm.llama.jinja;

import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * A Jinja template, rendered the way llama.cpp renders chat templates.
 * <p>
 * This is a port of llama.cpp's own template engine, so a model's chat template gives the same text here as in llama.cpp.
 * A parsed template can be rendered many times, also from several threads at once.
 */
public final class Template {
    
    /** How deeply templates, values and macro calls may nest */
    static final int RECURSION_LIMIT = 128;
    
    private final String source;
    private final Node.Program program;
    
    private Template(String source, Node.Program program) {
        this.source = source;
        this.program = program;
    }
    
    /**
     * Parse a template.
     *
     * @param source the template's text
     * @return the parsed template
     * @throws TemplateException if the template is not valid
     */
    public static Template parse(String source) {
        Lexer.Result lexed = Lexer.tokenize(source);
        return new Template(lexed.source(), Parser.parse(lexed));
    }
    
    /** The template's text, after line endings were normalized */
    public String getSource() {
        return source;
    }
    
    /**
     * Render the template.
     *
     * @param variables the variables, as maps, lists, strings, numbers, booleans and nulls, or values from {@link ffm.llama.json.Json}
     * @return the rendered text
     * @throws TemplateException if rendering fails, also when the template calls {@code raise_exception}
     */
    public String render(Map<String, ?> variables) {
        return render(variables, ZonedDateTime.now());
    }
    
    /**
     * Render the template, with a given time for {@code strftime_now}.
     *
     * @param variables the variables
     * @param now the time that {@code strftime_now} formats
     * @return the rendered text
     */
    public String render(Map<String, ?> variables, ZonedDateTime now) {
        StringBuilder out = new StringBuilder();
        for (Part part : renderParts(variables, now)) out.append(part.text());
        return out.toString();
    }
    
    JString execute(Context ctx) {
        List<Value> results = new ArrayList<>();
        for (Node node : program.body) results.add(node.execute(ctx));
        JString text = new JString();
        Node.gather(new Value.ArrayValue(results), text, 0);
        return text;
    }
    
    /**
     * A piece of rendered text.
     *
     * @param text the text
     * @param fromInput whether all of it came from input variables, and not from the template itself
     * @param media whether it is a media marker, from {@link Variables#markMedia}
     */
    public record Part(String text, boolean fromInput, boolean media) {}
    
    /**
     * Render the template, and tell which text came from the variables.
     * <p>
     * llama.cpp uses this to keep special tokens that a user typed from being read as real special tokens.
     *
     * @param variables the variables
     * @param now the time that {@code strftime_now} formats
     * @return the rendered text, in pieces
     */
    public List<Part> renderParts(Map<String, ?> variables, ZonedDateTime now) {
        Variables vars = new Variables();
        if (variables != null) variables.forEach(vars::input);
        return renderParts(vars, now);
    }
    
    /**
     * Render the template with variables that are set one after another, some marked as input.
     *
     * @param variables the variables
     * @param now the time that {@code strftime_now} formats
     * @return the rendered text, in pieces
     */
    public List<Part> renderParts(Variables variables, ZonedDateTime now) {
        Context ctx = new Context(source, now);
        if (variables.speech != null) TtsNorm.install(ctx, variables.speech);
        for (Variables.Entry e : variables.entries) {
            if (e.markers != null) {
                markMedia(ctx.get(e.name), e.markers, 0);
            } else {
                ctx.set(e.name, Value.fromJava(e.value, e.input ? JString.MARK_INPUT : 0, 0));
            }
        }
        JString text = execute(ctx);
        // neighbors with the same mark are joined, as llama.cpp's gather_string_parts does, and empty parts are kept
        List<Part> parts = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        int currentMark = 0;
        boolean started = false;
        for (JString.Part part : text.parts) {
            int mark = part.mark() & (JString.MARK_INPUT | MARK_MEDIA);
            if (started && mark != currentMark) {
                parts.add(new Part(current.toString(), currentMark != 0, (currentMark & MARK_MEDIA) != 0));
                current.setLength(0);
            }
            started = true;
            currentMark = mark;
            current.append(part.text());
        }
        if (started) parts.add(new Part(current.toString(), currentMark != 0, (currentMark & MARK_MEDIA) != 0));
        return Collections.unmodifiableList(parts);
    }
    
    static final int MARK_MEDIA = 2;
    
    private static void markMedia(Value value, List<String> markers, int depth) {
        if (depth > RECURSION_LIMIT) return;
        if (value instanceof Value.StrValue s) {
            List<JString.Part> out = new ArrayList<>();
            for (JString.Part part : s.value.parts) {
                String text = part.text();
                int start = 0;
                while (true) {
                    int pos = -1;
                    String hit = null;
                    for (String m : markers) {
                        int p = text.indexOf(m, start);
                        if (p >= 0 && (pos < 0 || p < pos)) {
                            pos = p;
                            hit = m;
                        }
                    }
                    if (hit == null) break;
                    if (pos > start) out.add(new JString.Part(part.mark(), text.substring(start, pos)));
                    out.add(new JString.Part(part.mark() | JString.MARK_INPUT | MARK_MEDIA, hit));
                    start = pos + hit.length();
                }
                if (start == 0 || start < text.length()) out.add(new JString.Part(part.mark(), text.substring(start)));
            }
            s.value.parts.clear();
            s.value.parts.addAll(out);
        } else if (value.isArray()) {
            for (Value item : value.asArray()) markMedia(item, markers, depth + 1);
        } else if (value.isObject()) {
            for (Value item : value.asObject().values()) markMedia(item, markers, depth + 1);
        }
    }
    
    /** Variables for a render, set in the order they were added */
    public static final class Variables {
        
        private record Entry(String name, Object value, boolean input, List<String> markers) {}
        
        private final List<Entry> entries = new ArrayList<>();
        private TtsNorm.Functions speech;
        
        /**
         * Give the template llama.cpp's text normalization functions for speech: {@code tts_norm_scan},
         * {@code tts_norm_sub}, {@code tts_dict} and {@code tts_g2p}. Only a model's {@code tts} template gets them.
         *
         * @param functions the model's dictionaries and pronunciations
         * @return these variables
         */
        public Variables speech(TtsNorm.Functions functions) {
            speech = functions;
            return this;
        }
        
        /**
         * Set a variable whose strings came from a user, so that {@link Part#fromInput()} tells them apart
         *
         * @param name the variable
         * @param value its value: maps, lists, strings, numbers, booleans and nulls, or values from {@link ffm.llama.json.Json}
         * @return these variables
         */
        public Variables input(String name, Object value) {
            entries.add(new Entry(name, value, true, null));
            return this;
        }
        
        /**
         * Set a variable that is part of the template's own text, such as a special token
         *
         * @param name the variable
         * @param value its value
         * @return these variables
         */
        public Variables trusted(String name, Object value) {
            entries.add(new Entry(name, value, false, null));
            return this;
        }
        
        /**
         * Mark where media markers occur in the strings of a variable set before, so that {@link Part#media()} finds them
         *
         * @param name the variable
         * @param markers the texts that stand for an image or audio clip
         * @return these variables
         */
        public Variables markMedia(String name, List<String> markers) {
            if (!markers.isEmpty()) entries.add(new Entry(name, null, false, List.copyOf(markers)));
            return this;
        }
    }
}
