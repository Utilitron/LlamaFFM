package ffm.llama.chat.peg;

/**
 * A handle to a parser in the arena a {@link PegBuilder} is building, with operators to combine it.
 * A port of llama.cpp's {@code common_peg_parser}.
 */
public final class Parser {
    
    final int id;
    private final PegBuilder builder;
    
    Parser(int id, PegBuilder builder) {
        this.id = id;
        this.builder = builder;
    }
    
    public int id() {
        return id;
    }
    
    /** This, then the other */
    public Parser plus(Parser other) {
        return builder.sequence(this, other);
    }
    
    public Parser plus(String literal) {
        return plus(builder.literal(literal));
    }
    
    /** This, or else the other */
    public Parser or(Parser other) {
        return builder.choice(this, other);
    }
    
    public Parser or(String literal) {
        return or(builder.literal(literal));
    }
    
    /** This, any whitespace, then the other. C++ writes it {@code <<} */
    public Parser then(Parser other) {
        return builder.sequence(this, builder.space(), other);
    }
    
    public Parser then(String literal) {
        return then(builder.literal(literal));
    }
}
