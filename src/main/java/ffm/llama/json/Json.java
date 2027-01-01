package ffm.llama.json;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A small JSON reader and writer. Values are {@link #NULL}, {@link Boolean}, {@link Long} for integers, {@link Double}
 * for other numbers, {@link String}, {@link List} and {@link Map}, which keeps the order of the keys.
 */
public final class Json {
    
    /** The JSON value null */
    public static final Object NULL = new Object() {
        @Override
        public String toString() {
            return "null";
        }
    };
    
    private final String text;
    private int pos;
    private int depth;
    
    private static final int MAX_DEPTH = 512;
    
    private Json(String text) {
        this.text = text;
    }
    
    /**
     * @throws IllegalArgumentException if the text is not one JSON value
     */
    public static Object parse(String text) {
        Json parser = new Json(text);
        parser.skipSpace();
        Object value = parser.value();
        parser.skipSpace();
        if (parser.pos != text.length()) throw parser.error("Unexpected text after the value");
        return value;
    }
    
    private IllegalArgumentException error(String message) {
        return new IllegalArgumentException(message + " at position " + pos + " of the JSON text");
    }
    
    private void skipSpace() {
        while (pos < text.length()) {
            char c = text.charAt(pos);
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            pos++;
        }
    }
    
    private Object value() {
        if (pos >= text.length()) throw error("Unexpected end");
        char c = text.charAt(pos);
        return switch (c) {
            case '{' -> object();
            case '[' -> array();
            case '"' -> string();
            case 't' -> word("true", Boolean.TRUE);
            case 'f' -> word("false", Boolean.FALSE);
            case 'n' -> word("null", NULL);
            default -> {
                if (c == '-' || (c >= '0' && c <= '9')) yield number();
                throw error("Unexpected character '" + c + "'");
            }
        };
    }
    
    private Object word(String word, Object value) {
        if (!text.startsWith(word, pos)) throw error("Expected " + word);
        pos += word.length();
        return value;
    }
    
    private Map<String, Object> object() {
        if (++depth > MAX_DEPTH) throw error("Nested too deeply");
        pos++;
        Map<String, Object> map = new LinkedHashMap<>();
        skipSpace();
        if (pos < text.length() && text.charAt(pos) == '}') {
            pos++;
            depth--;
            return map;
        }
        while (true) {
            skipSpace();
            if (pos >= text.length() || text.charAt(pos) != '"') throw error("Expected a key");
            String key = string();
            skipSpace();
            if (pos >= text.length() || text.charAt(pos) != ':') throw error("Expected ':'");
            pos++;
            skipSpace();
            // The last value of a repeated key counts, as in most readers
            map.put(key, value());
            skipSpace();
            if (pos >= text.length()) throw error("Unexpected end");
            char c = text.charAt(pos++);
            if (c == '}') break;
            if (c != ',') throw error("Expected ',' or '}'");
        }
        depth--;
        return map;
    }
    
    private List<Object> array() {
        if (++depth > MAX_DEPTH) throw error("Nested too deeply");
        pos++;
        List<Object> list = new ArrayList<>();
        skipSpace();
        if (pos < text.length() && text.charAt(pos) == ']') {
            pos++;
            depth--;
            return list;
        }
        while (true) {
            skipSpace();
            list.add(value());
            skipSpace();
            if (pos >= text.length()) throw error("Unexpected end");
            char c = text.charAt(pos++);
            if (c == ']') break;
            if (c != ',') throw error("Expected ',' or ']'");
        }
        depth--;
        return list;
    }
    
    private String string() {
        pos++;
        StringBuilder out = new StringBuilder();
        while (true) {
            if (pos >= text.length()) throw error("Unterminated string");
            char c = text.charAt(pos++);
            if (c == '"') return out.toString();
            if (c < 0x20) throw error("Control character in a string");
            if (c != '\\') {
                out.append(c);
                continue;
            }
            if (pos >= text.length()) throw error("Unterminated string");
            char e = text.charAt(pos++);
            switch (e) {
                case '"', '\\', '/' -> out.append(e);
                case 'b' -> out.append('\b');
                case 'f' -> out.append('\f');
                case 'n' -> out.append('\n');
                case 'r' -> out.append('\r');
                case 't' -> out.append('\t');
                case 'u' -> {
                    if (pos + 4 > text.length()) throw error("Invalid \\u escape");
                    try {
                        out.append((char) Integer.parseInt(text.substring(pos, pos + 4), 16));
                    } catch (NumberFormatException ex) {
                        throw error("Invalid \\u escape");
                    }
                    pos += 4;
                }
                default -> throw error("Invalid escape \\" + e);
            }
        }
    }
    
    private Object number() {
        int start = pos;
        if (text.charAt(pos) == '-') pos++;
        int digits = pos;
        while (pos < text.length() && Character.isDigit(text.charAt(pos))) pos++;
        if (pos == digits) throw error("Invalid number");
        if (text.charAt(digits) == '0' && pos - digits > 1) throw error("Invalid number");
        boolean integer = true;
        if (pos < text.length() && text.charAt(pos) == '.') {
            integer = false;
            pos++;
            int fraction = pos;
            while (pos < text.length() && Character.isDigit(text.charAt(pos))) pos++;
            if (pos == fraction) throw error("Invalid number");
        }
        if (pos < text.length() && (text.charAt(pos) == 'e' || text.charAt(pos) == 'E')) {
            integer = false;
            pos++;
            if (pos < text.length() && (text.charAt(pos) == '+' || text.charAt(pos) == '-')) pos++;
            int exponent = pos;
            while (pos < text.length() && Character.isDigit(text.charAt(pos))) pos++;
            if (pos == exponent) throw error("Invalid number");
        }
        String number = text.substring(start, pos);
        if (integer) {
            try {
                return Long.parseLong(number);
            } catch (NumberFormatException tooLarge) {
                return Double.parseDouble(number);
            }
        }
        return Double.parseDouble(number);
    }
    
    // ============================================================================
    // WRITING
    // ============================================================================
    
    /**
     * Write a value compactly, as nlohmann::json's {@code dump()} does, which llama.cpp uses
     */
    public static String write(Object value) {
        StringBuilder out = new StringBuilder();
        write(value, out);
        return out.toString();
    }
    
    private static void write(Object value, StringBuilder out) {
        switch (value) {
            case null -> out.append("null");
            case Boolean flag -> out.append(flag);
            case String text -> quote(text, out);
            case Double number -> out.append(number(number));
            case Float number -> out.append(number(number.doubleValue()));
            case Number number -> out.append(number.longValue());
            case Map<?, ?> map -> {
                out.append('{');
                boolean first = true;
                for (Map.Entry<?, ?> entry : map.entrySet()) {
                    if (!first) out.append(',');
                    first = false;
                    quote(String.valueOf(entry.getKey()), out);
                    out.append(':');
                    write(entry.getValue(), out);
                }
                out.append('}');
            }
            case List<?> list -> {
                out.append('[');
                for (int i = 0; i < list.size(); i++) {
                    if (i > 0) out.append(',');
                    write(list.get(i), out);
                }
                out.append(']');
            }
            default -> {
                if (value == NULL) out.append("null");
                else quote(value.toString(), out);
            }
        }
    }
    
    /** Quote a string for JSON */
    public static String quote(String text) {
        StringBuilder out = new StringBuilder(text.length() + 2);
        quote(text, out);
        return out.toString();
    }
    
    private static void quote(String text, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (c < 0x20) out.append(String.format(java.util.Locale.ROOT, "\\u%04x", (int) c));
                    else out.append(c);
                }
            }
        }
        out.append('"');
    }
    
    /** The shortest text that reads back as the same number, in nlohmann::json's format */
    static String number(double value) {
        if (Double.isNaN(value) || Double.isInfinite(value)) return "null";
        if (value == 0) return (1 / value < 0) ? "-0.0" : "0.0";
        BigDecimal exact = new BigDecimal(Double.toString(value)).stripTrailingZeros();
        String digits = exact.unscaledValue().abs().toString();
        // The number is 0.digits * 10^exponent
        int exponent = digits.length() - exact.scale();
        String sign = value < 0 ? "-" : "";
        if (-4 < exponent && exponent <= 15) {
            StringBuilder out = new StringBuilder(sign);
            if (exponent <= 0) {
                out.append("0.").append("0".repeat(-exponent)).append(digits);
            } else if (exponent >= digits.length()) {
                out.append(digits).append("0".repeat(exponent - digits.length())).append(".0");
            } else {
                out.append(digits, 0, exponent).append('.').append(digits.substring(exponent));
            }
            return out.toString();
        }
        int power = exponent - 1;
        StringBuilder out = new StringBuilder(sign).append(digits.charAt(0));
        if (digits.length() > 1) out.append('.').append(digits.substring(1));
        out.append('e').append(power < 0 ? '-' : '+');
        int magnitude = Math.abs(power);
        if (magnitude < 10) out.append('0');
        out.append(magnitude);
        return out.toString();
    }
}
