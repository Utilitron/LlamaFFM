package ffm.llama.chat.peg;

/** Thrown when the input is nested deeper than a parser allows */
public final class PegRecursionException extends IllegalArgumentException {
    private static final long serialVersionUID = 1L;
    
    public PegRecursionException(String message) {
        super(message);
    }
}
