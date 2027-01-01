package ffm.llama.jinja;

import ffm.llama.jinja.Token.Type;

import java.util.ArrayList;
import java.util.List;

/** Splits a template into tokens, as llama.cpp's jinja::lexer does, with trim_blocks and lstrip_blocks on */
final class Lexer {
    
    record Result(List<Token> tokens, String source) {}
    
    private static final String[][] MAPPING = {
            {"{%-", "OPEN_STATEMENT"}, {"-%}", "CLOSE_STATEMENT"}, {"{{-", "OPEN_EXPRESSION"}, {"-}}", "CLOSE_EXPRESSION"},
            {"{%", "OPEN_STATEMENT"}, {"%}", "CLOSE_STATEMENT"}, {"{{", "OPEN_EXPRESSION"}, {"}}", "CLOSE_EXPRESSION"},
            {"(", "OPEN_PAREN"}, {")", "CLOSE_PAREN"}, {"{", "OPEN_CURLY_BRACKET"}, {"}", "CLOSE_CURLY_BRACKET"},
            {"[", "OPEN_SQUARE_BRACKET"}, {"]", "CLOSE_SQUARE_BRACKET"}, {",", "COMMA"}, {".", "DOT"}, {":", "COLON"}, {"|", "PIPE"},
            {"<=", "COMPARISON_BINARY_OPERATOR"}, {">=", "COMPARISON_BINARY_OPERATOR"}, {"==", "COMPARISON_BINARY_OPERATOR"},
            {"!=", "COMPARISON_BINARY_OPERATOR"}, {"<", "COMPARISON_BINARY_OPERATOR"}, {">", "COMPARISON_BINARY_OPERATOR"},
            {"+", "ADDITIVE_BINARY_OPERATOR"}, {"-", "ADDITIVE_BINARY_OPERATOR"}, {"~", "ADDITIVE_BINARY_OPERATOR"},
            {"**", "POWER_OPERATOR"}, {"*", "MULTIPLICATIVE_BINARY_OPERATOR"}, {"//", "MULTIPLICATIVE_BINARY_OPERATOR"},
            {"/", "MULTIPLICATIVE_BINARY_OPERATOR"}, {"%", "MULTIPLICATIVE_BINARY_OPERATOR"}, {"=", "EQUALS"},
    };
    
    private final String original;
    private String src;
    private int pos;
    
    private Lexer(String source) {
        this.original = source;
    }
    
    static Result tokenize(String source) {
        return new Lexer(source).run();
    }
    
    private char at(int i) {
        return i < src.length() ? src.charAt(i) : '\0';
    }
    
    private boolean nextIs(String chars, int n) {
        if (pos + n >= src.length()) return false;
        return chars.indexOf(src.charAt(pos + n)) >= 0;
    }
    
    static boolean isSpace(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == 0x0b;
    }
    
    static boolean isDigit(char c) {
        return c >= '0' && c <= '9';
    }
    
    static boolean isWord(char c) {
        return isDigit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }
    
    private interface CharTest {
        boolean test(char c);
    }
    
    private String consumeWhile(CharTest test) {
        StringBuilder out = new StringBuilder();
        while (test.test(at(pos))) {
            if (at(pos) == '\\') {
                ++pos;
                if (pos >= src.length()) throw TemplateException.at("lexer", "unexpected end of input after escape character", original, pos);
                char escaped = src.charAt(pos++);
                if (escaped == 'x') {
                    if (pos + 1 >= src.length()) throw TemplateException.at("lexer", "incomplete hexadecimal escape", original, pos);
                    int value;
                    try {
                        String hex = src.substring(pos, pos + 2);
                        if (!hex.chars().allMatch(c -> Character.digit(c, 16) >= 0)) throw new NumberFormatException();
                        value = Integer.parseInt(hex, 16);
                    } catch (NumberFormatException e) {
                        throw TemplateException.at("lexer", "invalid hexadecimal escape", original, pos);
                    }
                    out.appendCodePoint(value);
                    pos += 2;
                    continue;
                }
                out.append(switch (escaped) {
                    case 'n' -> '\n';
                    case 't' -> '\t';
                    case 'r' -> '\r';
                    case 'b' -> '\b';
                    case 'f' -> '\f';
                    case 'v' -> (char) 0x0b;
                    case '\\' -> '\\';
                    case '\'' -> '\'';
                    case '"' -> '"';
                    default -> throw TemplateException.at("lexer", "unknown escape character \\" + escaped, original, pos);
                });
                continue;
            }
            out.append(src.charAt(pos++));
            if (pos > src.length()) throw TemplateException.at("lexer", "unexpected end of input during consume_while", original, pos);
        }
        return out.toString();
    }
    
    private static String lstrip(String s) {
        int i = 0;
        while (i < s.length() && " \t\r\n".indexOf(s.charAt(i)) >= 0) i++;
        return s.substring(i);
    }
    
    private static String rstrip(String s) {
        int i = s.length();
        while (i > 0 && " \t\r\n".indexOf(s.charAt(i - 1)) >= 0) i--;
        return s.substring(0, i);
    }
    
    private Result run() {
        List<Token> tokens = new ArrayList<>();
        if (original.isEmpty()) return new Result(tokens, original);
        src = original.replace("\r\n", "\n").replace('\r', '\n');
        if (original.endsWith("\n")) src = src.substring(0, src.length() - 1);
        
        pos = 0;
        int curlyDepth = 0;
        while (pos < src.length()) {
            int startPos = pos;
            Type last = tokens.isEmpty() ? Type.CLOSE_STATEMENT : tokens.getLast().type();
            
            if (last == Type.CLOSE_STATEMENT || last == Type.CLOSE_EXPRESSION || last == Type.COMMENT) {
                boolean canRemoveNewline = false;
                boolean rstripBlock = false;
                if (pos > 3) {
                    char c0 = src.charAt(pos - 3), c1 = src.charAt(pos - 2), c2 = src.charAt(pos - 1);
                    rstripBlock = c0 == '-' && (c1 == '%' || c1 == '}' || c1 == '#') && c2 == '}';
                    canRemoveNewline = (c1 == '#' || c1 == '%' || c1 == '-') && c2 == '}';
                }
                int start = pos;
                int end = start;
                while (pos < src.length() && !(src.charAt(pos) == '{' && nextIs("%{#", 1))) end = ++pos;
                
                // lstrip_blocks: whitespace before a block on its own line goes
                if (at(pos) == '{' && nextIs("%#-", 1)) {
                    int current = end;
                    while (current > start) {
                        char c = src.charAt(current - 1);
                        if (current == 1) {
                            end = 0;
                            break;
                        }
                        if (c == '\n') {
                            end = current;
                            break;
                        }
                        if (!isSpace(c)) break;
                        --current;
                    }
                }
                String text = src.substring(start, Math.max(start, end));
                if (canRemoveNewline && text.startsWith("\n")) text = text.substring(1);
                if (rstripBlock) text = lstrip(text);
                boolean lstripBlock = at(pos) == '{' && nextIs("{%#", 1) && nextIs("-", 2);
                if (lstripBlock) text = rstrip(text);
                if (!text.isEmpty()) {
                    tokens.add(new Token(Type.TEXT, text, startPos));
                    continue;
                }
            }
            
            if (at(pos) == '{' && nextIs("#", 1)) {
                startPos = pos;
                pos += 2;
                StringBuilder comment = new StringBuilder();
                while (!(at(pos) == '#' && nextIs("}", 1))) {
                    if (pos + 2 >= src.length()) throw TemplateException.at("lexer", "missing end of comment tag", original, pos);
                    comment.append(src.charAt(pos++));
                }
                tokens.add(new Token(Type.COMMENT, comment.toString(), startPos));
                pos += 2;
                continue;
            }
            
            if (at(pos) == '-' && (last == Type.OPEN_EXPRESSION || last == Type.OPEN_STATEMENT)) {
                pos++;
                if (pos >= src.length()) break;
            }
            
            consumeWhile(Lexer::isSpace);
            if (pos >= src.length()) break;
            char ch = src.charAt(pos);
            
            boolean matched = false;
            for (String[] entry : MAPPING) {
                String seq = entry[0];
                startPos = pos;
                if (seq.equals("}}") && curlyDepth > 0) continue;
                if (src.startsWith(seq, pos)) {
                    Type type = Type.valueOf(entry[1]);
                    tokens.add(new Token(type, seq, startPos));
                    if (type == Type.OPEN_EXPRESSION) curlyDepth = 0;
                    else if (type == Type.OPEN_CURLY_BRACKET) ++curlyDepth;
                    else if (type == Type.CLOSE_CURLY_BRACKET) --curlyDepth;
                    pos += seq.length();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            
            if (ch == '\'' || ch == '"') {
                startPos = pos;
                ++pos;
                String str = consumeWhile(c -> c != ch && c != '\0');
                if (pos >= src.length()) throw TemplateException.at("lexer", "missing closing quote", original, startPos);
                tokens.add(new Token(Type.STRING_LITERAL, str, startPos));
                ++pos;
                continue;
            }
            if (isDigit(ch)) {
                startPos = pos;
                String num = consumeWhile(Lexer::isDigit);
                if (last != Type.DOT && at(pos) == '.' && pos + 1 < src.length() && isDigit(src.charAt(pos + 1))) {
                    ++pos;
                    num += "." + consumeWhile(Lexer::isDigit);
                }
                tokens.add(new Token(Type.NUMERIC_LITERAL, num, startPos));
                continue;
            }
            if (isWord(ch)) {
                startPos = pos;
                tokens.add(new Token(Type.IDENTIFIER, consumeWhile(Lexer::isWord), startPos));
                continue;
            }
            throw TemplateException.at("lexer", "unexpected character: " + ch, original, pos);
        }
        return new Result(tokens, src);
    }
}
