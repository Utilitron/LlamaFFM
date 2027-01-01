package ffm.llama.jinja;

/** An error that a template raised itself, or a call with wrong arguments */
class RaisedException extends TemplateException {
    private static final long serialVersionUID = 1L;
    
    RaisedException(String message) {
        super(message);
    }
}
