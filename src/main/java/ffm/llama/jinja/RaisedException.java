package ffm.llama.jinja;

/** An error that a template raised itself, or a call with wrong arguments */
class RaisedException extends TemplateException {
    RaisedException(String message) {
        super(message);
    }
}
