package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;

/**
 * A string that remembers which parts came from the template and which from the input, as llama.cpp's
 * jinja::string does. A mark of 0 is template text; any other mark is input, with bit 0 always set.
 */
final class JString {
    
    static final int MARK_INPUT = 1;
    
    record Part(int mark, String text) {
        boolean isInput() {
            return mark != 0;
        }
    }
    
    final List<Part> parts = new ArrayList<>();
    
    JString() {}
    
    JString(String text) {
        this(text, 0);
    }
    
    JString(String text, int mark) {
        parts.add(new Part(normalize(mark), text));
    }
    
    static int normalize(int mark) {
        return mark != 0 ? mark | MARK_INPUT : 0;
    }
    
    JString copy() {
        JString copy = new JString();
        copy.parts.addAll(parts);
        return copy;
    }
    
    void markInput(int mark) {
        parts.replaceAll(p -> new Part(normalize(mark), p.text()));
    }
    
    String str() {
        if (parts.size() == 1) return parts.getFirst().text();
        StringBuilder out = new StringBuilder();
        for (Part part : parts) out.append(part.text());
        return out.toString();
    }
    
    int length() {
        int length = 0;
        for (Part part : parts) length += part.text().length();
        return length;
    }
    
    boolean isEmpty() {
        for (Part part : parts) if (!part.text().isEmpty()) return false;
        return true;
    }
    
    /** The bits set in every part, 0 if there are none */
    int commonMark() {
        if (parts.isEmpty()) return 0;
        int mark = -1;
        for (Part part : parts) mark &= part.mark();
        return mark;
    }
    
    void markInputBasedOn(JString other) {
        int mark = other.commonMark();
        parts.replaceAll(p -> new Part(p.mark() | mark, p.text()));
    }
    
    JString append(JString other) {
        parts.addAll(other.parts);
        return this;
    }
    
    JString append(String text) {
        parts.add(new Part(0, text));
        return this;
    }
    
    /** A transformation applied to each part on its own, keeping its mark */
    JString transform(UnaryOperator<String> function) {
        JString out = new JString();
        for (Part part : parts) out.parts.add(new Part(part.mark(), function.apply(part.text())));
        return out;
    }
    
    /** The characters from start to end, with their marks */
    JString substring(int start, int end) {
        JString out = new JString();
        int offset = 0;
        for (Part part : parts) {
            int from = Math.max(start, offset), to = Math.min(end, offset + part.text().length());
            if (from < to) out.parts.add(new Part(part.mark(), part.text().substring(from - offset, to - offset)));
            offset += part.text().length();
        }
        if (out.parts.isEmpty() && !parts.isEmpty()) out.parts.add(new Part(parts.getFirst().mark(), ""));
        return out;
    }
    
    boolean isUppercase() {
        for (Part part : parts) for (char c : part.text().toCharArray()) if (c >= 'a' && c <= 'z') return false;
        return true;
    }
    
    boolean isLowercase() {
        for (Part part : parts) for (char c : part.text().toCharArray()) if (c >= 'A' && c <= 'Z') return false;
        return true;
    }
    
    boolean isAlphanumeric() {
        if (isEmpty()) return false;
        for (Part part : parts) {
            for (char c : part.text().toCharArray()) {
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))) return false;
            }
        }
        return true;
    }
    
    static String upper(String s) {
        StringBuilder out = new StringBuilder(s.length());
        for (char c : s.toCharArray()) out.append(c >= 'a' && c <= 'z' ? (char) (c - 32) : c);
        return out.toString();
    }
    
    static String lower(String s) {
        StringBuilder out = new StringBuilder(s.length());
        for (char c : s.toCharArray()) out.append(c >= 'A' && c <= 'Z' ? (char) (c + 32) : c);
        return out.toString();
    }
    
    JString uppercase() {
        return transform(JString::upper);
    }
    
    JString lowercase() {
        return transform(JString::lower);
    }
    
    JString capitalize() {
        return transform(s -> s.isEmpty() ? s : upper(s.substring(0, 1)) + lower(s.substring(1)));
    }
    
    JString titlecase() {
        return transform(s -> {
            StringBuilder out = new StringBuilder(s.length());
            boolean next = true;
            for (char c : s.toCharArray()) {
                if (Lexer.isSpace(c)) {
                    next = true;
                    out.append(c);
                } else if (next) {
                    out.append(upper(String.valueOf(c)));
                    next = false;
                } else {
                    out.append(lower(String.valueOf(c)));
                }
            }
            return out.toString();
        });
    }
    
    static boolean isUnicodeSpace(int cp) {
        return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680
                || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }
    
    JString strip(boolean left, boolean right, String chars) {
        if (parts.isEmpty()) return copy();
        String full = str();
        int start = 0, end = full.length();
        if (left) {
            while (start < end) {
                int cp = full.codePointAt(start);
                if (!matches(cp, chars)) break;
                start += Character.charCount(cp);
            }
        }
        if (right) {
            while (end > start) {
                int cp = full.codePointBefore(end);
                if (!matches(cp, chars)) break;
                end -= Character.charCount(cp);
            }
        }
        // unlike a slice, a part that is stripped away is dropped, also when none is left, as in llama.cpp
        JString out = new JString();
        int offset = 0;
        for (Part part : parts) {
            int from = Math.max(start, offset), to = Math.min(end, offset + part.text().length());
            if (from < to) out.parts.add(new Part(part.mark(), part.text().substring(from - offset, to - offset)));
            offset += part.text().length();
        }
        return out;
    }
    
    private static boolean matches(int cp, String chars) {
        return chars != null ? chars.codePoints().anyMatch(c -> c == cp) : isUnicodeSpace(cp);
    }
    
    @Override
    public boolean equals(Object other) {
        return other instanceof JString s && str().equals(s.str());
    }
    
    @Override
    public int hashCode() {
        return str().hashCode();
    }
    
    @Override
    public String toString() {
        return str();
    }
}
