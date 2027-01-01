package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.List;

/** The binary operators, with llama.cpp's rules for mixed types */
final class Operators {
    
    private Operators() {}
    
    static Value binary(Context ctx, String op, Value left, Value right) {
        if (op.equals("==")) return Value.of(left.equivalent(right));
        if (op.equals("!=")) return Value.of(!left.equivalent(right));
        
        if (left.isUndefined() || right.isUndefined()) {
            if (right.isUndefined() && (op.equals("in") || op.equals("not in"))) return Value.of(op.equals("not in"));
            if (op.equals("+") || op.equals("~")) {
                Value joined = concatNull(left, right);
                if (joined != null) return joined;
            }
            throw new TemplateException("Cannot perform operation " + op + " on undefined values");
        } else if (left.isNone() || right.isNone()) {
            if (!right.isNone() && (op.equals("in") || op.equals("not in"))) {
                boolean member = isIn(ctx, left, right);
                return Value.of(op.equals("in") == member);
            }
            if (op.equals("+") || op.equals("~")) {
                Value joined = concatNull(left, right);
                if (joined != null) return joined;
            }
            throw new TemplateException("Cannot perform operation on null values");
        }
        
        if (left.isNumber() && right.isNumber()) {
            double a = left.asFloat(), b = right.asFloat();
            switch (op) {
                case "+", "-", "*" -> {
                    double result = op.equals("+") ? a + b : op.equals("-") ? a - b : a * b;
                    if (left.isFloat() || right.isFloat()) return Value.of(result);
                    long x = left.asInt(), y = right.asInt();
                    // Exact where the numbers fit, as Python's integers are
                    try {
                        return Value.of(op.equals("+") ? Math.addExact(x, y) : op.equals("-") ? Math.subtractExact(x, y) : Math.multiplyExact(x, y));
                    } catch (ArithmeticException e) {
                        return Value.of(Value.floatToInt(result));
                    }
                }
                case "/" -> {
                    return Value.of(a / b);
                }
                case "//" -> {
                    if (left.isInt() && right.isInt()) {
                        long x = left.asInt(), y = right.asInt();
                        if (y == 0) throw new TemplateException("integer division by zero");
                        return Value.of(Math.floorDiv(x, y));
                    }
                    return Value.of(Math.floor(a / b));
                }
                case "%" -> {
                    if (left.isInt() && right.isInt()) {
                        long x = left.asInt(), y = right.asInt();
                        if (y == 0) throw new TemplateException("integer modulo by zero");
                        return Value.of(Math.floorMod(x, y));
                    }
                    double rem = a % b;
                    if (rem != 0) {
                        if ((rem < 0) != (b < 0)) rem += b;
                    } else {
                        rem = Math.copySign(0.0, b);
                    }
                    return Value.of(rem);
                }
                case "<" -> {
                    return Value.of(a < b);
                }
                case ">" -> {
                    return Value.of(a > b);
                }
                case ">=" -> {
                    return Value.of(a >= b);
                }
                case "<=" -> {
                    return Value.of(a <= b);
                }
                default -> {
                }
            }
        }
        
        if (left.isArray() && right.isArray() && op.equals("+")) {
            List<Value> items = new ArrayList<>(left.asArray());
            items.addAll(right.asArray());
            return new Value.ArrayValue(items);
        }
        if (right.isArray() && (op.equals("in") || op.equals("not in"))) {
            return Value.of(op.equals("in") == isIn(ctx, left, right));
        }
        if ((left.isString() || right.isString()) && (op.equals("~") || op.equals("+"))) {
            return Value.of(left.asString().append(right.asString()));
        }
        if (op.equals("*") && ((left.isString() && right.isInt()) || (left.isInt() && right.isString()))) {
            JString text = left.isString() ? left.asString() : right.asString();
            long repeat = right.isInt() ? right.asInt() : left.asInt();
            JString out = new JString();
            for (long i = 0; i < repeat; i++) out.append(text);
            return Value.of(out);
        }
        if (left.isString() && right.isString()) {
            if (op.equals("in") || op.equals("not in")) return Value.of(op.equals("in") == isIn(ctx, left, right));
            int c = compareUtf8(left.asString().str(), right.asString().str());
            switch (op) {
                case "<" -> {
                    return Value.of(c < 0);
                }
                case ">" -> {
                    return Value.of(c > 0);
                }
                case "<=" -> {
                    return Value.of(c <= 0);
                }
                case ">=" -> {
                    return Value.of(c >= 0);
                }
                default -> {
                }
            }
        }
        if (right.isObject() && (op.equals("in") || op.equals("not in"))) {
            return Value.of(op.equals("in") == isIn(ctx, left, right));
        }
        throw new TemplateException("Unknown operator \"" + op + "\" between " + left.type() + " and " + right.type());
    }
    
    /** Strings compare by code point, as their UTF-8 bytes do */
    static int compareUtf8(String a, String b) {
        int i = 0, j = 0;
        while (i < a.length() && j < b.length()) {
            int x = a.codePointAt(i), y = b.codePointAt(j);
            if (x != y) return Integer.compare(x, y);
            i += Character.charCount(x);
            j += Character.charCount(y);
        }
        return Integer.compare(a.length() - i, b.length() - j);
    }
    
    private static Value concatNull(Value left, Value right) {
        boolean leftNull = left.isNone() || left.isUndefined();
        boolean rightNull = right.isNone() || right.isUndefined();
        if ((leftNull && right.isString()) || (rightNull && left.isString())) {
            JString l = leftNull ? new JString() : left.asString();
            JString r = rightNull ? new JString() : right.asString();
            return Value.of(l.append(r));
        }
        return null;
    }
    
    private static boolean isIn(Context ctx, Value needle, Value haystack) {
        return Builtins.GLOBAL.get("test_is_in").apply(new Args(ctx).add(needle).add(haystack)).asBool();
    }
}
