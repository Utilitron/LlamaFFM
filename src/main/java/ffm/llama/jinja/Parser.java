package ffm.llama.jinja;

import ffm.llama.jinja.Token.Type;

import java.util.ArrayList;
import java.util.List;

/** Builds the tree of a template from its tokens, as llama.cpp's jinja::parser does */
final class Parser {
    
    private final List<Token> tokens;
    private final String source;
    private int current;
    private int depth;
    
    private Parser(List<Token> tokens, String source) {
        this.tokens = tokens;
        this.source = source;
    }
    
    static Node.Program parse(Lexer.Result lexed) {
        return new Parser(lexed.tokens(), lexed.source()).program();
    }
    
    private Node.Program program() {
        List<Node> body = new ArrayList<>();
        while (current < tokens.size()) body.add(any());
        return new Node.Program(body);
    }
    
    private TemplateException error(String message, int pos) {
        return TemplateException.at("parser", message, source, pos);
    }
    
    private void enter() {
        if (++depth > Template.RECURSION_LIMIT) {
            throw error("Parser Error: template is nested more than " + Template.RECURSION_LIMIT + " levels deep", peek(0).pos());
        }
    }
    
    private void leave() {
        depth--;
    }
    
    private <T extends Node> T at(int start, T node) {
        node.pos = tokens.get(Math.min(start, tokens.size() - 1)).pos();
        return node;
    }
    
    private Token peek(int offset) {
        if (current + offset >= tokens.size()) return new Token(Type.EOF, "", 0);
        return tokens.get(current + offset);
    }
    
    private Token next() {
        if (current >= tokens.size()) throw error("Parser Error: Unexpected EOF", tokens.isEmpty() ? 0 : tokens.getLast().pos());
        return tokens.get(current++);
    }
    
    private Token expect(Type type, String message) {
        Token t = peek(0);
        if (t.type() != type) throw error("Parser Error: " + message + " (Got " + t.value() + ")", t.pos());
        current++;
        return t;
    }
    
    private void expectIdentifier(String name) {
        Token t = peek(0);
        if (t.type() != Type.IDENTIFIER || !t.value().equals(name)) throw error("Expected identifier: " + name, t.pos());
        current++;
    }
    
    private boolean is(Type type) {
        return peek(0).type() == type;
    }
    
    private boolean isIdentifier(String name) {
        return peek(0).type() == Type.IDENTIFIER && peek(0).value().equals(name);
    }
    
    private boolean isStatement(String... names) {
        if (peek(0).type() != Type.OPEN_STATEMENT || peek(1).type() != Type.IDENTIFIER) return false;
        String value = peek(1).value();
        for (String name : names) if (name.equals(value)) return true;
        return false;
    }
    
    private void requireMore() {
        if (current >= tokens.size()) throw error("Parser Error: Unexpected EOF", tokens.isEmpty() ? 0 : tokens.getLast().pos());
    }
    
    private Node any() {
        enter();
        try {
            int start = current;
            return switch (peek(0).type()) {
                case COMMENT -> at(start, new Node.Comment(next().value()));
                case TEXT -> at(start, new Node.Literal(Value.of(next().value()), "StringLiteral"));
                case OPEN_STATEMENT -> statement();
                case OPEN_EXPRESSION -> expressionBlock();
                default -> throw error("Unexpected token type", peek(0).pos());
            };
        } finally {
            leave();
        }
    }
    
    private Node expressionBlock() {
        expect(Type.OPEN_EXPRESSION, "Expected {{");
        Node result = expressionSequence(false, false);
        expect(Type.CLOSE_EXPRESSION, "Expected }}");
        return result;
    }
    
    private List<Node> until(String... names) {
        List<Node> body = new ArrayList<>();
        while (!isStatement(names)) {
            requireMore();
            body.add(any());
        }
        return body;
    }
    
    private void end(String name) {
        expect(Type.OPEN_STATEMENT, "Expected {%");
        expectIdentifier(name);
        expect(Type.CLOSE_STATEMENT, "Expected %}");
    }
    
    private Node statement() {
        expect(Type.OPEN_STATEMENT, "Expected {%");
        if (peek(0).type() != Type.IDENTIFIER) throw error("Unknown statement", peek(0).pos());
        int start = current;
        String name = next().value();
        switch (name) {
            case "set" -> {
                return set(start);
            }
            case "if" -> {
                Node result = ifStatement(start);
                end("endif");
                return result;
            }
            case "macro" -> {
                Node macroName = primary();
                List<Node> parameters = args(false);
                expect(Type.CLOSE_STATEMENT, "Expected %}");
                List<Node> body = until("endmacro");
                end("endmacro");
                return at(start, new Node.Macro(macroName, parameters, body));
            }
            case "for" -> {
                Node result = forStatement(start);
                end("endfor");
                return result;
            }
            case "break" -> {
                expect(Type.CLOSE_STATEMENT, "Expected %}");
                return at(start, new Node.Break());
            }
            case "continue" -> {
                expect(Type.CLOSE_STATEMENT, "Expected %}");
                return at(start, new Node.Continue());
            }
            case "call" -> {
                List<Node> callerParameters = is(Type.OPEN_PAREN) ? args(false) : new ArrayList<>();
                Node callee = primary();
                if (!(callee instanceof Node.Identifier)) throw error("Expected identifier", peek(0).pos());
                List<Node> callArgs = args(true);
                expect(Type.CLOSE_STATEMENT, "Expected %}");
                List<Node> body = until("endcall");
                end("endcall");
                Node.Call call = at(start, new Node.Call(callee, callArgs));
                return at(start, new Node.CallBlock(call, callerParameters, body));
            }
            case "filter" -> {
                Node filter = primary();
                if (filter instanceof Node.Identifier && is(Type.OPEN_PAREN)) filter = callExpression(filter);
                expect(Type.CLOSE_STATEMENT, "Expected %}");
                List<Node> body = until("endfilter");
                end("endfilter");
                return at(start, new Node.FilterBlock(filter, body));
            }
            case "generation", "endgeneration" -> {
                Node result = at(start, new Node.Noop());
                ++current;
                return result;
            }
            default -> throw error("Unknown statement: " + name, tokens.get(start).pos());
        }
    }
    
    private Node set(int start) {
        Node left = expressionSequence(false, false);
        Node value = null;
        List<Node> body = new ArrayList<>();
        if (is(Type.EQUALS)) {
            ++current;
            value = expressionSequence(false, false);
        } else {
            expect(Type.CLOSE_STATEMENT, "Expected %}");
            body = until("endset");
            expect(Type.OPEN_STATEMENT, "Expected {%");
            expectIdentifier("endset");
        }
        expect(Type.CLOSE_STATEMENT, "Expected %}");
        return at(start, new Node.Set(left, value, body));
    }
    
    private Node ifStatement(int start) {
        Node test = expression();
        expect(Type.CLOSE_STATEMENT, "Expected %}");
        List<Node> body = until("elif", "else", "endif");
        List<Node> alternate = new ArrayList<>();
        if (isStatement("elif")) {
            int pos = current;
            current += 2;
            enter();
            try {
                alternate.add(ifStatement(pos));
            } finally {
                leave();
            }
        } else if (isStatement("else")) {
            current += 2;
            expect(Type.CLOSE_STATEMENT, "Expected %}");
            alternate = until("endif");
        }
        return at(start, new Node.If(test, body, alternate));
    }
    
    private boolean isTupleEnd() {
        return is(Type.CLOSE_EXPRESSION) || is(Type.CLOSE_STATEMENT) || is(Type.CLOSE_PAREN);
    }
    
    private Node expressionSequence(boolean primary, boolean parentheses) {
        int start = current;
        List<Node> items = new ArrayList<>();
        boolean tuple = false;
        while (true) {
            if (!items.isEmpty()) expect(Type.COMMA, "Expected ,");
            if (isTupleEnd()) break;
            items.add(primary ? primary() : expression());
            if (is(Type.COMMA)) tuple = true;
            else break;
        }
        if (!tuple) {
            if (!items.isEmpty()) return items.getFirst();
            if (!parentheses) throw error("Parser Error: Expected expression (Got " + peek(0).value() + ")", peek(0).pos());
        }
        return at(start, new Node.TupleLiteral(items));
    }
    
    private Node forStatement(int start) {
        Node loopVar = expressionSequence(true, false);
        if (!isIdentifier("in")) throw error("Expected 'in'", peek(0).pos());
        ++current;
        Node iterable = expression();
        expect(Type.CLOSE_STATEMENT, "Expected %}");
        List<Node> body = until("endfor", "else");
        List<Node> otherwise = new ArrayList<>();
        if (isStatement("else")) {
            current += 2;
            expect(Type.CLOSE_STATEMENT, "Expected %}");
            otherwise = until("endfor");
        }
        return at(start, new Node.For(loopVar, iterable, body, otherwise));
    }
    
    private Node expression() {
        return ifExpression();
    }
    
    private Node ifExpression() {
        enter();
        try {
            Node a = logicalOr();
            if (isIdentifier("if")) {
                int start = current;
                ++current;
                Node test = logicalOr();
                if (isIdentifier("else")) {
                    int pos = current;
                    ++current;
                    Node otherwise = ifExpression();
                    return at(pos, new Node.Ternary(test, a, otherwise));
                }
                return at(start, new Node.Select(a, test));
            }
            return a;
        } finally {
            leave();
        }
    }
    
    private Node logicalOr() {
        Node left = logicalAnd();
        while (isIdentifier("or")) {
            int start = current;
            String op = next().value();
            left = at(start, new Node.Binary(op, left, logicalAnd()));
        }
        return left;
    }
    
    private Node logicalAnd() {
        Node left = negation();
        while (isIdentifier("and")) {
            int start = current;
            String op = next().value();
            left = at(start, new Node.Binary(op, left, negation()));
        }
        return left;
    }
    
    private Node negation() {
        if (isIdentifier("not")) {
            enter();
            try {
                int start = current;
                String op = next().value();
                return at(start, new Node.Unary(op, negation()));
            } finally {
                leave();
            }
        }
        return comparison();
    }
    
    private Node comparison() {
        List<Node> operands = new ArrayList<>();
        List<String> ops = new ArrayList<>();
        operands.add(additive());
        int pos = current;
        while (true) {
            String op;
            if (isIdentifier("not") && peek(1).type() == Type.IDENTIFIER && peek(1).value().equals("in")) {
                op = "not in";
                current += 2;
            } else if (isIdentifier("in") || is(Type.COMPARISON_BINARY_OPERATOR)) {
                op = next().value();
            } else {
                break;
            }
            ops.add(op);
            operands.add(additive());
        }
        if (ops.isEmpty()) return operands.getFirst();
        if (ops.size() == 1) return at(pos, new Node.Binary(ops.getFirst(), operands.get(0), operands.get(1)));
        return at(pos, new Node.ComparisonChain(operands, ops));
    }
    
    private Node additive() {
        Node left = multiplicative();
        while (is(Type.ADDITIVE_BINARY_OPERATOR)) {
            int start = current;
            String op = next().value();
            left = at(start, new Node.Binary(op, left, multiplicative()));
        }
        return left;
    }
    
    private Node multiplicative() {
        Node left = test();
        while (is(Type.MULTIPLICATIVE_BINARY_OPERATOR)) {
            int start = current;
            String op = next().value();
            left = at(start, new Node.Binary(op, left, test()));
        }
        return left;
    }
    
    private Node test() {
        Node operand = filter();
        while (isIdentifier("is")) {
            int start = current;
            ++current;
            boolean negate = false;
            if (isIdentifier("not")) {
                ++current;
                negate = true;
            }
            Node test = primary();
            if (is(Type.OPEN_PAREN)) {
                test = callExpression(test);
            } else if (is(Type.NUMERIC_LITERAL) || is(Type.STRING_LITERAL) || is(Type.OPEN_CURLY_BRACKET) || is(Type.OPEN_SQUARE_BRACKET)
                    || (is(Type.IDENTIFIER) && !isIdentifier("and") && !isIdentifier("or") && !isIdentifier("else"))) {
                int callPos = current;
                List<Node> args = new ArrayList<>();
                args.add(unary());
                test = at(callPos, new Node.Call(test, args));
            }
            operand = at(start, new Node.Test(operand, negate, test));
        }
        return operand;
    }
    
    private Node filter() {
        Node operand = unary();
        while (is(Type.PIPE)) {
            int start = current;
            ++current;
            Node filter = primary();
            if (is(Type.OPEN_PAREN)) filter = callExpression(filter);
            operand = at(start, new Node.Filter(operand, filter));
        }
        return operand;
    }
    
    private Node unary() {
        if (is(Type.ADDITIVE_BINARY_OPERATOR) && !peek(0).value().equals("~")) {
            enter();
            try {
                int start = current;
                String op = next().value();
                return at(start, new Node.Unary(op, unary()));
            } finally {
                leave();
            }
        }
        Node member = member(primary());
        return is(Type.OPEN_PAREN) ? callExpression(member) : member;
    }
    
    private Node callExpression(Node callee) {
        int start = current;
        Node call = at(start, new Node.Call(callee, args(true)));
        Node member = member(call);
        if (!is(Type.OPEN_PAREN)) return member;
        enter();
        try {
            return callExpression(member);
        } finally {
            leave();
        }
    }
    
    private List<Node> args(boolean allowSpread) {
        expect(Type.OPEN_PAREN, "Expected (");
        List<Node> args = new ArrayList<>();
        while (!is(Type.CLOSE_PAREN)) {
            requireMore();
            Token t = peek(0);
            Node arg;
            if (t.type() == Type.POWER_OPERATOR || (t.type() == Type.MULTIPLICATIVE_BINARY_OPERATOR && t.value().equals("*"))) {
                if (!allowSpread) throw error("Unexpected token: " + t.value(), t.pos());
                int start = current;
                ++current;
                arg = at(start, new Node.Spread(expression(), t.type() == Type.POWER_OPERATOR));
            } else {
                arg = expression();
                if (is(Type.EQUALS)) {
                    int start = current;
                    ++current;
                    arg = at(start, new Node.KeywordArgument(arg, expression()));
                }
            }
            args.add(arg);
            if (is(Type.COMMA)) ++current;
        }
        expect(Type.CLOSE_PAREN, "Expected )");
        return args;
    }
    
    private Node member(Node object) {
        int start = current;
        while (is(Type.DOT) || is(Type.OPEN_SQUARE_BRACKET)) {
            Token op = next();
            boolean computed = op.type() == Type.OPEN_SQUARE_BRACKET;
            Node property;
            if (computed) {
                property = memberArguments();
                expect(Type.CLOSE_SQUARE_BRACKET, "Expected ]");
            } else {
                property = primary();
            }
            object = at(start, new Node.Member(object, property, computed));
        }
        return object;
    }
    
    private Node memberArguments() {
        List<Node> slices = new ArrayList<>();
        boolean slice = false;
        int start = current;
        while (!is(Type.CLOSE_SQUARE_BRACKET)) {
            requireMore();
            if (is(Type.COLON)) {
                slices.add(null);
                ++current;
                slice = true;
            } else {
                slices.add(expression());
                if (is(Type.COLON)) {
                    ++current;
                    slice = true;
                }
            }
        }
        if (slice) {
            return at(start, new Node.Slice(!slices.isEmpty() ? slices.get(0) : null, slices.size() > 1 ? slices.get(1) : null,
                    slices.size() > 2 ? slices.get(2) : null));
        }
        if (slices.isEmpty()) return at(start, new Node.Blank());
        return slices.getFirst();
    }
    
    private Node primary() {
        int start = current;
        Token t = next();
        switch (t.type()) {
            case NUMERIC_LITERAL -> {
                if (t.value().contains(".")) return at(start, new Node.Literal(Value.of(Double.parseDouble(t.value())), "FloatLiteral"));
                try {
                    return at(start, new Node.Literal(Value.of(Long.parseLong(t.value())), "IntegerLiteral"));
                } catch (NumberFormatException e) {
                    throw error("Integer literal out of range: " + t.value(), t.pos());
                }
            }
            case STRING_LITERAL -> {
                StringBuilder value = new StringBuilder(t.value());
                while (is(Type.STRING_LITERAL)) value.append(next().value());
                return at(start, new Node.Literal(Value.of(value.toString()), "StringLiteral"));
            }
            case IDENTIFIER -> {
                return at(start, new Node.Identifier(t.value()));
            }
            case OPEN_PAREN -> {
                Node expression = expressionSequence(false, true);
                expect(Type.CLOSE_PAREN, "Expected )");
                return expression;
            }
            case OPEN_SQUARE_BRACKET -> {
                List<Node> values = new ArrayList<>();
                while (!is(Type.CLOSE_SQUARE_BRACKET)) {
                    requireMore();
                    values.add(expression());
                    if (is(Type.COMMA)) ++current;
                }
                ++current;
                return at(start, new Node.ArrayLiteral(values));
            }
            case OPEN_CURLY_BRACKET -> {
                List<Node[]> pairs = new ArrayList<>();
                while (!is(Type.CLOSE_CURLY_BRACKET)) {
                    requireMore();
                    Node key = expression();
                    expect(Type.COLON, "Expected :");
                    pairs.add(new Node[]{key, expression()});
                    if (is(Type.COMMA)) ++current;
                }
                ++current;
                return at(start, new Node.ObjectLiteral(pairs));
            }
            default -> throw error("Unexpected token: " + t.value() + " of type " + t.type(), t.pos());
        }
    }
}
