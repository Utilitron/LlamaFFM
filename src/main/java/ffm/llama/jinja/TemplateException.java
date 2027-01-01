package ffm.llama.jinja;

/** A template that cannot be read, or that fails while it is rendered */
public class TemplateException extends RuntimeException {
    private static final long serialVersionUID = 1L;
    
    public TemplateException(String message) {
        super(message);
    }
    
    public TemplateException(String message, Throwable cause) {
        super(message, cause);
    }
    
    static TemplateException at(String tag, String message, String source, int pos) {
        return new TemplateException(tag + ": " + message + "\n" + peek(source, pos));
    }
    
    /** The source around a position, for an error message */
    static String peek(String source, int pos) {
        if (source == null || source.isEmpty()) return "(no source available)";
        int start = Math.max(0, pos - 40);
        int end = Math.min(pos + 40, source.length());
        start = Math.min(start, end);
        return "..." + source.substring(start, end).replace("\n", "\u21b5") + "...\n" + " ".repeat(Math.max(0, pos - start) + 3) + "^";
    }
}
