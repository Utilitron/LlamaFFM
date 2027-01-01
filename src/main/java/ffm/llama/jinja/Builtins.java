package ffm.llama.jinja;

import ffm.llama.jinja.Value.Builtin;
import ffm.llama.jinja.Value.Kind;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** The global functions, tests, filters and methods, as in llama.cpp's value.cpp */
final class Builtins {
    
    private Builtins() {}
    
    static final Map<String, Builtin> GLOBAL = new HashMap<>();
    static final Map<String, Builtin> INT = new HashMap<>();
    static final Map<String, Builtin> FLOAT = new HashMap<>();
    static final Map<String, Builtin> STRING = new HashMap<>();
    static final Map<String, Builtin> BOOL = new HashMap<>();
    static final Map<String, Builtin> ARRAY = new HashMap<>();
    static final Map<String, Builtin> OBJECT = new HashMap<>();
    static final Map<String, Builtin> NONE = new HashMap<>();
    static final Map<String, Builtin> UNDEFINED = new HashMap<>();
    
    // ---------------------------------------------------------------- lookup
    
    static Value findMethod(Context ctx, String name, Value input) {
        if (ctx.stats) {
            Value.markUsed(input, false, 0);
            input.op(name);
        }
        Builtin builtin = input.builtins().get(name);
        return builtin != null ? new Value.FuncValue(name, builtin, input) : null;
    }
    
    static Value method(Context ctx, String name, Value input, boolean undefinedIfMissing) {
        Value function = findMethod(ctx, name, input);
        if (function != null) return function;
        if (undefinedIfMissing) return Value.undefined(name);
        throw new TemplateException("Unknown (built-in) filter '" + name + "' for type " + input.type());
    }
    
    static Value applyFilter(Context ctx, String name, Value input, Args args) {
        name = switch (name) {
            case "count" -> "length";
            case "d" -> "default";
            case "e" -> "escape";
            case "trim" -> "strip";
            default -> name;
        };
        if (!input.isUndefined() && !input.isString() && switch (name) {
            case "capitalize", "lower", "replace", "strip", "title", "upper", "wordcount" -> true;
            default -> false;
        }) {
            input = Value.of(input.asString());
        }
        return method(ctx, name, input, false).invoke(args);
    }
    
    // ---------------------------------------------------------------- helpers
    
    /** Python's repr of a float */
    static String floatRepr(double value) {
        if (Double.isNaN(value)) return "nan";
        if (Double.isInfinite(value)) return value < 0 ? "-inf" : "inf";
        if (value == 0) return (1 / value < 0) ? "-0.0" : "0.0";
        // Java writes the shortest digits that read back, as Python does; only the layout differs
        BigDecimal exact = new BigDecimal(Double.toString(Math.abs(value))).stripTrailingZeros();
        // Java writes at least two digits, where one may already read back
        if (exact.precision() == 2) {
            BigDecimal shorter = exact.round(new java.math.MathContext(1, java.math.RoundingMode.HALF_EVEN));
            if (shorter.doubleValue() == Math.abs(value)) exact = shorter.stripTrailingZeros();
        }
        String digits = exact.unscaledValue().toString();
        int exponent = digits.length() - 1 - exact.scale();
        String sign = value < 0 ? "-" : "";
        if (exponent >= -4 && exponent < 16) {
            String text = exact.toPlainString();
            if (!text.contains(".")) text += ".0";
            return sign + text;
        }
        String mantissa = digits.length() > 1 ? digits.charAt(0) + "." + digits.substring(1) : digits;
        return sign + mantissa + "e" + (exponent < 0 ? "-" : "+") + String.format(Locale.ROOT, "%02d", Math.abs(exponent));
    }
    
    static String floatJson(double value) {
        if (Double.isNaN(value)) return "NaN";
        if (Double.isInfinite(value)) return value < 0 ? "-Infinity" : "Infinity";
        return floatRepr(value);
    }
    
    static String stringRepr(Value value) {
        if (value.isString()) {
            String text = value.asString().str();
            return text.indexOf('\'') >= 0 ? toJson(value, -1, ", ", ": ", false) : "'" + text + "'";
        }
        return value.repr();
    }
    
    static String toJson(Value value, int indent, String itemSep, String keySep, boolean sortKeys) {
        StringBuilder out = new StringBuilder();
        toJson(out, value, 0, indent, itemSep, keySep, sortKeys);
        return out.toString();
    }
    
    private static void toJson(StringBuilder out, Value value, int level, int indent, String itemSep, String keySep, boolean sortKeys) {
        String pad = indent > 0 ? " ".repeat(level * indent) : "";
        String inner = indent > 0 ? " ".repeat(indent) : "";
        String newline = indent >= 0 ? "\n" : "";
        if (value.isNone() || value.isUndefined()) {
            out.append("null");
        } else if (value.isBool()) {
            out.append(value.asBool() ? "true" : "false");
        } else if (value.isInt()) {
            out.append(value.asInt());
        } else if (value.isFloat()) {
            out.append(floatJson(value.asFloat()));
        } else if (value.isString()) {
            quote(out, value.asString().str());
        } else if ((value.isArray() || value.isObject()) && level >= Template.RECURSION_LIMIT) {
            throw new TemplateException("value is nested more than " + Template.RECURSION_LIMIT + " levels deep");
        } else if (value.isArray()) {
            List<Value> items = value.asArray();
            out.append('[');
            if (!items.isEmpty()) {
                out.append(newline);
                for (int i = 0; i < items.size(); i++) {
                    out.append(pad).append(inner);
                    toJson(out, items.get(i), level + 1, indent, itemSep, keySep, sortKeys);
                    if (i < items.size() - 1) out.append(itemSep);
                    out.append(newline);
                }
                out.append(pad);
            }
            out.append(']');
        } else if (value.isObject()) {
            List<Map.Entry<String, Value>> items = new ArrayList<>();
            for (Map.Entry<Value.Key, Value> e : value.asObject().entrySet()) {
                Value key = e.getKey().value;
                items.add(Map.entry(key.isFloat() ? floatJson(key.asFloat()) : key.asString().str(), e.getValue()));
            }
            if (sortKeys) items.sort((a, b) -> Operators.compareUtf8(a.getKey(), b.getKey()));
            out.append('{');
            if (!items.isEmpty()) {
                out.append(newline);
                for (int i = 0; i < items.size(); i++) {
                    out.append(pad).append(inner);
                    quote(out, items.get(i).getKey());
                    out.append(keySep);
                    toJson(out, items.get(i).getValue(), level + 1, indent, itemSep, keySep, sortKeys);
                    if (i < items.size() - 1) out.append(itemSep);
                    out.append(newline);
                }
                out.append(pad);
            }
            out.append('}');
        } else {
            out.append("null");
        }
    }
    
    private static void quote(StringBuilder out, String text) {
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
                    if (c < 0x20) out.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    else out.append(c);
                }
            }
        }
        out.append('"');
    }
    
    /** Escape everything outside ASCII inside the strings of a JSON text */
    private static String ensureAscii(String json) {
        StringBuilder out = new StringBuilder(json.length());
        for (int i = 0; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c < 0x80) out.append(c);
            else out.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
        }
        return out.toString();
    }
    
    private static void addInputMark(JString text, int[] mark, boolean[] hasString) {
        for (JString.Part part : text.parts) {
            if (part.isInput()) {
                hasString[0] = true;
                mark[0] &= text.commonMark();
                return;
            }
        }
    }
    
    /** Keep in mark only the bits common to every string inside a value */
    private static void commonStringMark(Value value, int[] mark, boolean[] hasString, boolean inputOnly, int depth) {
        if (value.isString()) {
            if (inputOnly) {
                addInputMark(value.asString(), mark, hasString);
            } else {
                hasString[0] = true;
                mark[0] &= value.asString().commonMark();
            }
            return;
        }
        if ((value.isArray() || value.isObject()) && depth >= Template.RECURSION_LIMIT) {
            throw new TemplateException("value is nested more than " + Template.RECURSION_LIMIT + " levels deep");
        }
        if (value.isArray()) {
            for (Value item : value.asArray()) commonStringMark(item, mark, hasString, inputOnly, depth + 1);
        } else if (value.isObject()) {
            for (Map.Entry<Value.Key, Value> e : value.asObject().entrySet()) {
                if (e.getKey().value.isString()) addInputMark(e.getKey().value.asString(), mark, hasString);
                commonStringMark(e.getValue(), mark, hasString, inputOnly, depth + 1);
            }
        }
    }
    
    static Value tojson(Args args) {
        args.ensureCount(1, 5);
        Value ascii = args.kwargOrPos("ensure_ascii", 1);
        Value indentValue = args.kwargOrPos("indent", 2);
        Value separatorsValue = args.kwargOrPos("separators", 3);
        Value sort = args.kwargOrPos("sort_keys", 4);
        int indent = indentValue.isInt() ? (int) indentValue.asInt() : -1;
        List<Value> separators = separatorsValue.isArray() ? separatorsValue.asArray() : List.of();
        String itemSep = !separators.isEmpty() ? separators.get(0).asString().str() : (indent < 0 ? ", " : ",");
        String keySep = separators.size() > 1 ? separators.get(1).asString().str() : ": ";
        if (args.ctx.stats) Value.markUsed(args.pos(0), true, 0);
        String json = toJson(args.pos(0), indent, itemSep, keySep, sort.asBool());
        if (ascii.asBool()) json = ensureAscii(json);
        JString result = new JString(json);
        int[] mark = {-1};
        boolean[] hasString = {false};
        commonStringMark(args.pos(0), mark, hasString, false, 0);
        for (int i = 0; i < separators.size() && i < 2; i++) commonStringMark(separators.get(i), mark, hasString, true, 0);
        if (hasString[0] && mark[0] != 0) result.markInput(mark[0]);
        return Value.of(result);
    }
    
    static Value attribute(Value value, Value attr, Value fallback) {
        if (!attr.isUndefined()) {
            if (value.isArray()) {
                Value index = attr;
                if (attr.isString()) {
                    String s = attr.asString().str();
                    if (!s.isEmpty() && s.chars().allMatch(c -> c >= '0' && c <= '9')) {
                        try {
                            index = Value.of(Long.parseLong(s));
                        } catch (NumberFormatException e) {
                            index = Value.undefined();
                        }
                    }
                }
                if (!index.isInt() && !index.isBool()) return fallback;
                long i = index.asInt();
                List<Value> items = value.asArray();
                if (i < 0) i += items.size();
                return i >= 0 && i < items.size() ? items.get((int) i) : fallback;
            } else if (value instanceof Value.ObjectValue object) {
                Value found = object.find(attr);
                return found != null ? found : fallback;
            }
        }
        return fallback;
    }
    
    enum Compare { EQ, GE, GT, LT, NE }
    
    static boolean compare(Value a, Value b, Compare op) {
        if (a.isNumber() && b.isNumber()) {
            double x = a.asFloat(), y = b.asFloat();
            return switch (op) {
                case EQ -> x == y;
                case GE -> x >= y;
                case GT -> x > y;
                case LT -> x < y;
                case NE -> x != y;
            };
        }
        if ((b.isString() && a.isNumber()) || (a.isString() && b.isNumber()) || (a.isString() && b.isString())) {
            int c = Operators.compareUtf8(a.asString().str(), b.asString().str());
            return switch (op) {
                case EQ -> c == 0;
                case GE -> c >= 0;
                case GT -> c > 0;
                case LT -> c < 0;
                case NE -> c != 0;
            };
        }
        if (a.isBool() && b.isBool()) {
            return switch (op) {
                case EQ -> a.asBool() == b.asBool();
                case NE -> a.asBool() != b.asBool();
                default -> throw new TemplateException("Unsupported comparison operator for bool type");
            };
        }
        if (op == Compare.EQ) return a.equivalent(b);
        if (op == Compare.NE) return !a.equivalent(b);
        return false;
    }
    
    private static Value normalizeCase(Value value, boolean caseSensitive) {
        return !caseSensitive && value.isString() ? Value.of(value.asString().lowercase()) : value;
    }
    
    static <T> List<T> slice(List<T> items, long start, long stop, long step) {
        long len = items.size();
        long direction = Long.signum(step);
        long from, to;
        if (direction >= 0) {
            from = start < 0 ? Math.max(len + start, 0) : Math.min(start, len);
            to = stop < 0 ? Math.max(len + stop, 0) : Math.min(stop, len);
        } else {
            from = start < 0 ? Math.max(len + start, 0) : Math.min(start, len - 1);
            to = stop < -1 ? Math.max(len + stop, -1) : Math.min(stop, len - 1);
        }
        List<T> result = new ArrayList<>();
        if (direction == 0) return result;
        for (long i = from; direction * i < direction * to; i += step) {
            if (i >= 0 && i < len) result.add(items.get((int) i));
        }
        return result;
    }
    
    private static long[] sliceArgs(Args args) {
        Value a0 = args.pos(1);
        Value a1 = args.pos(2, Value.undefined());
        Value a2 = args.pos(3, Value.undefined());
        long start, stop, step;
        if (args.count() == 1) {
            start = 0;
            stop = a0.asInt();
            step = 1;
        } else if (args.count() == 2) {
            start = a0.asInt();
            stop = a1.asInt();
            step = 1;
        } else {
            start = a0.asInt();
            stop = a1.asInt();
            step = a2.asInt();
        }
        if (step == 0) throw new RaisedException("slice step cannot be zero");
        return new long[]{start, stop, step};
    }
    
    static Value defaultValue(Args args) {
        args.ensureCount(2, 3);
        boolean checkBool = args.kwargOrPos("boolean", 2).asBool();
        Value input = args.pos(0);
        boolean missing = checkBool ? !input.asBool() : input.isUndefined() || input.isNone();
        return missing ? args.pos(1) : input;
    }
    
    static Value toObject(Args args) {
        Value.ObjectValue out = new Value.ObjectValue();
        Value iterable = args.pos(0, Value.undefined());
        boolean iterableFirst = false;
        if (iterable.isArray()) {
            iterableFirst = true;
            for (Value item : iterable.asArray()) {
                if (item.isArray() && item.asArray().size() == 2) {
                    out.insert(item.asArray().get(0), item.asArray().get(1));
                } else {
                    throw new RaisedException("namespace/dict() iterable argument must consist of tuples, not " + item.type());
                }
            }
        } else if (iterable.isObject()) {
            iterableFirst = true;
            for (Map.Entry<Value.Key, Value> e : iterable.asObject().entrySet()) out.insert(e.getKey().value, e.getValue());
        }
        for (Value arg : args.values) {
            if (arg instanceof Value.KwargValue k) {
                out.insert(k.key, k.value);
            } else if (!iterableFirst) {
                throw new RaisedException("namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not " + arg.type());
            }
            iterableFirst = false;
        }
        return out;
    }
    
    private static Builtin isKind(Kind... kinds) {
        return args -> {
            args.ensureCount(1);
            Value v = args.pos(0);
            for (Kind kind : kinds) if (v.kind == kind || (kind == Kind.ARRAY && v.kind == Kind.TUPLE)) return Value.TRUE;
            return Value.FALSE;
        };
    }
    
    private static Builtin compareTest(Compare op) {
        return args -> {
            args.ensureCount(2, 2);
            return Value.of(compare(args.pos(0), args.pos(1), op));
        };
    }
    
    private static Builtin selectOrReject(boolean reject, boolean lookupAttribute) {
        return args -> {
            int testPos = lookupAttribute ? 2 : 1;
            args.ensureCount(testPos);
            args.ensure(args.pos(0), Kind.ARRAY);
            Value attr = null;
            if (lookupAttribute) {
                attr = args.pos(1);
                args.ensure(attr, Kind.STRING);
            }
            Builtin test = null;
            if (args.count() > testPos) {
                args.ensure(args.pos(testPos), Kind.STRING);
                String name = args.pos(testPos).asString().str();
                test = GLOBAL.get("test_is_" + name);
                if (test == null) throw new RaisedException(args.name + ": unknown test '" + name + "'");
            }
            List<Value> out = new ArrayList<>();
            for (Value item : args.pos(0).asArray()) {
                Value v = lookupAttribute ? attribute(item, attr, Value.undefined()) : item;
                boolean selected;
                if (test == null) {
                    selected = v.asBool();
                } else {
                    Args testArgs = new Args(args.ctx).add(v);
                    for (int i = testPos + 1; i < args.count(); i++) testArgs.add(args.pos(i));
                    selected = test.apply(testArgs).asBool();
                }
                if (reject) selected = !selected;
                if (selected) out.add(item);
            }
            return new Value.ArrayValue(out);
        };
    }
    
    private static Value notImplemented(String what) {
        throw new Node.NotImplementedException(what);
    }
    
    // ---------------------------------------------------------------- global
    
    static {
        GLOBAL.put("raise_exception", args -> {
            args.ensureVals(Kind.STRING);
            throw new RaisedException("Jinja Exception: " + args.pos(0).asString().str());
        });
        GLOBAL.put("dict", Builtins::toObject);
        GLOBAL.put("namespace", args -> {
            Value.ObjectValue out = (Value.ObjectValue) toObject(args);
            out.hasBuiltins = false;
            return out;
        });
        GLOBAL.put("strftime_now", args -> {
            args.ensureVals(Kind.STRING);
            return Value.of(Strftime.format(args.pos(0).asString().str(), args.ctx.now));
        });
        GLOBAL.put("range", args -> {
            args.ensureCount(1, 3);
            args.ensureVals(1, Kind.INTEGER, Kind.INTEGER, Kind.INTEGER);
            for (int i = 1; i < args.count(); i++) args.ensure(args.pos(i), Kind.INTEGER);
            long start, stop, step;
            if (args.count() == 1) {
                start = 0;
                stop = args.pos(0).asInt();
                step = 1;
            } else if (args.count() == 2) {
                start = args.pos(0).asInt();
                stop = args.pos(1).asInt();
                step = 1;
            } else {
                start = args.pos(0).asInt();
                stop = args.pos(1).asInt();
                step = args.pos(2).asInt();
            }
            if (step == 0) throw new RaisedException("range() step argument must not be zero");
            List<Value> out = new ArrayList<>();
            if (step > 0) for (long i = start; i < stop; i += step) out.add(Value.of(i));
            else for (long i = start; i > stop; i += step) out.add(Value.of(i));
            return new Value.ArrayValue(out);
        });
        GLOBAL.put("tojson", Builtins::tojson);
        GLOBAL.put("test_is_boolean", isKind(Kind.BOOLEAN));
        GLOBAL.put("test_is_callable", isKind(Kind.FUNCTION));
        GLOBAL.put("test_is_odd", args -> {
            args.ensureVals(Kind.INTEGER);
            return Value.of(args.pos(0).asInt() % 2 != 0);
        });
        GLOBAL.put("test_is_even", args -> {
            args.ensureVals(Kind.INTEGER);
            return Value.of(args.pos(0).asInt() % 2 == 0);
        });
        GLOBAL.put("test_is_false", args -> {
            args.ensureCount(1);
            return Value.of(args.pos(0).isBool() && !args.pos(0).asBool());
        });
        GLOBAL.put("test_is_true", args -> {
            args.ensureCount(1);
            return Value.of(args.pos(0).isBool() && args.pos(0).asBool());
        });
        GLOBAL.put("test_is_divisibleby", args -> {
            args.ensureVals(Kind.INTEGER, Kind.INTEGER);
            long a = args.pos(0).asInt(), b = args.pos(1).asInt();
            if (b == 0) throw new TemplateException("divisibleby: division by zero");
            return Value.of(b == -1 || a % b == 0);
        });
        GLOBAL.put("test_is_string", isKind(Kind.STRING));
        GLOBAL.put("test_is_integer", isKind(Kind.INTEGER));
        GLOBAL.put("test_is_float", isKind(Kind.REAL));
        GLOBAL.put("test_is_number", isKind(Kind.INTEGER, Kind.REAL));
        GLOBAL.put("test_is_iterable", isKind(Kind.OBJECT, Kind.ARRAY, Kind.STRING, Kind.UNDEFINED));
        GLOBAL.put("test_is_sequence", isKind(Kind.OBJECT, Kind.ARRAY, Kind.STRING, Kind.UNDEFINED));
        GLOBAL.put("test_is_mapping", isKind(Kind.OBJECT));
        GLOBAL.put("test_is_lower", args -> {
            args.ensureVals(Kind.STRING);
            return Value.of(args.pos(0).asString().isLowercase());
        });
        GLOBAL.put("test_is_upper", args -> {
            args.ensureVals(Kind.STRING);
            return Value.of(args.pos(0).asString().isUppercase());
        });
        GLOBAL.put("test_is_none", isKind(Kind.NONE));
        GLOBAL.put("test_is_defined", args -> {
            args.ensureCount(1);
            return Value.of(!args.pos(0).isUndefined());
        });
        GLOBAL.put("test_is_undefined", isKind(Kind.UNDEFINED));
        GLOBAL.put("test_is_eq", compareTest(Compare.EQ));
        GLOBAL.put("test_is_equalto", compareTest(Compare.EQ));
        GLOBAL.put("test_is_ge", compareTest(Compare.GE));
        GLOBAL.put("test_is_gt", compareTest(Compare.GT));
        GLOBAL.put("test_is_greaterthan", compareTest(Compare.GT));
        GLOBAL.put("test_is_lt", compareTest(Compare.LT));
        GLOBAL.put("test_is_lessthan", compareTest(Compare.LT));
        GLOBAL.put("test_is_ne", compareTest(Compare.NE));
        GLOBAL.put("test_is_in", args -> {
            args.ensureCount(2);
            Value needle = args.pos(0), haystack = args.pos(1);
            if (haystack.isUndefined()) return Value.FALSE;
            if (haystack.isArray()) {
                for (Value item : haystack.asArray()) if (needle.equivalent(item)) return Value.TRUE;
                return Value.FALSE;
            }
            if (haystack.isString()) {
                if (!needle.isString()) {
                    throw new RaisedException("'in' test expects args[1] as string when args[0] is string, got args[1] as " + needle.type());
                }
                return Value.of(haystack.asString().str().contains(needle.asString().str()));
            }
            if (haystack instanceof Value.ObjectValue object) return Value.of(object.hasKey(needle));
            throw new RaisedException("'in' test expects iterable as first argument, got " + haystack.type());
        });
        GLOBAL.put("test_is_test", args -> {
            args.ensureVals(Kind.STRING);
            return Value.of(GLOBAL.containsKey("test_is_" + args.pos(0).asString().str()));
        });
        GLOBAL.put("test_is_sameas", args -> {
            args.ensureCount(2);
            Value a = args.pos(0), b = args.pos(1);
            boolean same = false;
            if (!a.isUndefined() && !b.isUndefined()) {
                if (a.isNone() && b.isNone()) same = true;
                else if (a.isBool() && b.isBool()) same = a.asBool() == b.asBool();
                else if (a.isInt() && b.isInt()) same = a.asInt() >= -5 && a.asInt() <= 256 && a.asInt() == b.asInt();
                else same = a == b;
            }
            return Value.of(same);
        });
        GLOBAL.put("test_is_escaped", args -> notImplemented("escaped test not implemented"));
        GLOBAL.put("test_is_filter", args -> notImplemented("filter test not implemented"));
    }
    
    // ---------------------------------------------------------------- numbers and booleans
    
    static {
        INT.put("default", Builtins::defaultValue);
        INT.put("abs", args -> {
            args.ensureVals(Kind.INTEGER);
            long v = args.pos(0).asInt();
            return Value.of(v < 0 ? -v : v);
        });
        INT.put("int", args -> {
            args.ensureVals(Kind.INTEGER);
            return Value.of(args.pos(0).asInt());
        });
        INT.put("float", args -> {
            args.ensureVals(Kind.INTEGER);
            return Value.of((double) args.pos(0).asInt());
        });
        INT.put("safe", Builtins::tojson);
        INT.put("string", Builtins::tojson);
        INT.put("tojson", Builtins::tojson);
        
        Builtin floatString = args -> {
            args.ensureVals(Kind.REAL);
            return Value.of(args.pos(0).asString());
        };
        FLOAT.put("default", Builtins::defaultValue);
        FLOAT.put("abs", args -> {
            args.ensureVals(Kind.REAL);
            return Value.of(Math.abs(args.pos(0).asFloat()));
        });
        FLOAT.put("int", args -> {
            args.ensureVals(Kind.REAL);
            return Value.of(Value.floatToInt(args.pos(0).asFloat()));
        });
        FLOAT.put("float", args -> {
            args.ensureVals(Kind.REAL);
            return Value.of(args.pos(0).asFloat());
        });
        FLOAT.put("safe", floatString);
        FLOAT.put("string", floatString);
        FLOAT.put("tojson", Builtins::tojson);
        
        Builtin boolString = args -> {
            args.ensureVals(Kind.BOOLEAN);
            return Value.of(args.pos(0).asBool() ? "True" : "False");
        };
        BOOL.put("default", Builtins::defaultValue);
        BOOL.put("int", args -> {
            args.ensureVals(Kind.BOOLEAN);
            return Value.of(args.pos(0).asBool() ? 1 : 0);
        });
        BOOL.put("float", args -> {
            args.ensureVals(Kind.BOOLEAN);
            return Value.of(args.pos(0).asBool() ? 1.0 : 0.0);
        });
        BOOL.put("safe", boolString);
        BOOL.put("string", boolString);
        BOOL.put("tojson", Builtins::tojson);
    }
    
    // ---------------------------------------------------------------- strings
    
    private static Value strip(Args args, boolean left, boolean right) {
        args.ensureKwargs("chars");
        args.ensureCount(1, 2);
        Value input = args.pos(0);
        if (!input.isString()) throw new RaisedException(args.name + "() first argument must be a string");
        Value chars = args.kwargOrPos("chars", 1);
        if (chars.isUndefined() || chars.isNone()) return Value.of(input.asString().strip(left, right, null));
        if (!chars.isString()) throw new RaisedException(args.name + "() argument must be None or str");
        return Value.of(input.asString().strip(left, right, chars.asString().str()));
    }
    
    private static Value derived(String text, Value from) {
        JString result = new JString(text);
        result.markInputBasedOn(from.asString());
        return Value.of(result);
    }
    
    private static Builtin stringCase(java.util.function.Function<JString, JString> change) {
        return args -> {
            args.ensureKwargs();
            args.ensureCount(1, 1);
            args.ensureVals(Kind.STRING);
            return Value.of(change.apply(args.pos(0).asString()));
        };
    }
    
    private static Value split(Args args, boolean fromRight) {
        args.ensureCount(1, 3);
        Value input = args.pos(0);
        if (!input.isString()) throw new RaisedException((fromRight ? "rsplit" : "split") + "() first argument must be a string");
        String text = input.asString().str();
        String delimiter = args.count() > 1 ? args.pos(1).asString().str() : " ";
        if (delimiter.isEmpty()) throw new RaisedException("empty separator");
        long maxSplit = args.count() > 2 ? args.pos(2).asInt() : -1;
        List<Value> result = new ArrayList<>();
        int pos;
        if (!fromRight) {
            while ((pos = text.indexOf(delimiter)) >= 0 && maxSplit != 0) {
                result.add(derived(text.substring(0, pos), input));
                text = text.substring(pos + delimiter.length());
                --maxSplit;
            }
            result.add(derived(text, input));
        } else {
            while ((pos = text.lastIndexOf(delimiter)) >= 0 && maxSplit != 0) {
                result.add(derived(text.substring(pos + delimiter.length()), input));
                text = text.substring(0, pos);
                --maxSplit;
            }
            result.add(derived(text, input));
            Collections.reverse(result);
        }
        return new Value.ArrayValue(result);
    }
    
    static {
        STRING.put("default", args -> {
            Value input = args.pos(0);
            if (!input.isString()) throw new RaisedException("default() first argument must be a string");
            Value fallback = args.count() > 1 && !args.pos(1).isUndefined() ? args.pos(1) : Value.of("");
            boolean checkBool = args.kwargOrPos("boolean", 2).asBool();
            return checkBool && !input.asBool() ? fallback : input;
        });
        STRING.put("upper", stringCase(JString::uppercase));
        STRING.put("lower", stringCase(JString::lowercase));
        STRING.put("title", stringCase(JString::titlecase));
        STRING.put("capitalize", stringCase(JString::capitalize));
        STRING.put("strip", args -> strip(args, true, true));
        STRING.put("rstrip", args -> strip(args, false, true));
        STRING.put("lstrip", args -> strip(args, true, false));
        STRING.put("isalnum", args -> {
            args.ensureKwargs();
            args.ensureCount(1, 1);
            args.ensureVals(Kind.STRING);
            return Value.of(args.pos(0).asString().isAlphanumeric());
        });
        STRING.put("length", args -> {
            args.ensureVals(Kind.STRING);
            String text = args.pos(0).asString().str();
            return Value.of(text.codePointCount(0, text.length()));
        });
        STRING.put("startswith", args -> {
            args.ensureVals(Kind.STRING, Kind.STRING);
            return Value.of(args.pos(0).asString().str().startsWith(args.pos(1).asString().str()));
        });
        STRING.put("endswith", args -> {
            args.ensureVals(Kind.STRING, Kind.STRING);
            return Value.of(args.pos(0).asString().str().endsWith(args.pos(1).asString().str()));
        });
        STRING.put("split", args -> split(args, false));
        STRING.put("rsplit", args -> split(args, true));
        STRING.put("replace", args -> {
            args.ensureVals(3, Kind.STRING, Kind.STRING, Kind.STRING, Kind.INTEGER);
            if (args.count() > 3) args.ensure(args.pos(3), Kind.INTEGER);
            String text = args.pos(0).asString().str();
            String from = args.pos(1).asString().str();
            String to = args.pos(2).asString().str();
            long count = args.count() > 3 ? args.pos(3).asInt() : -1;
            if (count != 0 && !from.equals(to)) {
                if (from.isEmpty()) {
                    long inserts = text.length() + 1L;
                    if (count > 0) inserts = Math.min(inserts, count);
                    StringBuilder out = new StringBuilder();
                    for (int i = 0; i < text.length(); i++) {
                        if (i < inserts) out.append(to);
                        out.append(text.charAt(i));
                    }
                    if (inserts > text.length()) out.append(to);
                    text = out.toString();
                } else {
                    StringBuilder out = new StringBuilder();
                    int last = 0, pos;
                    while (count != 0 && (pos = text.indexOf(from, last)) >= 0) {
                        out.append(text, last, pos).append(to);
                        last = pos + from.length();
                        if (count > 0) --count;
                    }
                    text = out.append(text.substring(last)).toString();
                }
            }
            return derived(text, args.pos(0));
        });
        STRING.put("format", args -> {
            Value input = args.pos(0);
            if (!input.isString()) throw new RaisedException("format() first argument must be a string");
            JString format = input.asString();
            int mark = format.commonMark();
            String text = format.str();
            JString result = new JString();
            StringBuilder literal = new StringBuilder();
            int argument = 1;
            for (int i = 0; i < text.length(); i++) {
                if (text.charAt(i) != '{') {
                    literal.append(text.charAt(i));
                    continue;
                }
                if (i + 1 >= text.length() || text.charAt(i + 1) != '}') {
                    throw new Node.NotImplementedException("format() only supports simple '{}' placeholders");
                }
                ++i;
                if (!literal.isEmpty()) {
                    result.parts.add(new JString.Part(mark, literal.toString()));
                    literal.setLength(0);
                }
                result.append(args.pos(argument++).asString());
            }
            if (!literal.isEmpty()) result.parts.add(new JString.Part(mark, literal.toString()));
            return Value.of(result);
        });
        STRING.put("int", args -> {
            Value input = args.pos(0);
            Value fallback = args.kwargOrPos("default", 1);
            Value baseValue = args.kwargOrPos("base", 2);
            int base = baseValue.isUndefined() ? 10 : (int) baseValue.asInt();
            if (base != 0 && (base < 2 || base > 36)) throw new RaisedException("int() base must be 0 or between 2 and 36");
            if (!input.isString()) throw new RaisedException("int() first argument must be a string");
            String text = input.asString().strip(true, true, null).str();
            String digits = text;
            int parseBase = base == 0 ? 10 : base;
            int prefix = !text.isEmpty() && (text.charAt(0) == '+' || text.charAt(0) == '-') ? 1 : 0;
            if (prefix + 2 < text.length() && text.charAt(prefix) == '0') {
                char c = text.charAt(prefix + 1);
                int prefixBase = c == 'x' || c == 'X' ? 16 : c == 'o' || c == 'O' ? 8 : c == 'b' || c == 'B' ? 2 : 0;
                if (prefixBase != 0 && (base == 0 || base == prefixBase)) {
                    // Python allows no sign or space after the prefix
                    char after = text.charAt(prefix + 2);
                    if (after == '+' || after == '-' || Character.isWhitespace(after)) return Value.of(fallback.isUndefined() ? 0 : fallback.asInt());
                    parseBase = prefixBase;
                    digits = text.substring(0, prefix) + text.substring(prefix + 2);
                }
            }
            try {
                String number = digits.startsWith("+") ? digits.substring(1) : digits;
                return Value.of(Long.parseLong(number, parseBase));
            } catch (NumberFormatException ignored) {
                // Try it as a float below
            }
            if (text.indexOf('x') < 0 && text.indexOf('X') < 0) {
                try {
                    double d = Double.parseDouble(text);
                    if (d >= -9223372036854775808.0 && d < 9223372036854775808.0 && !text.endsWith("d") && !text.endsWith("f")
                            && !text.endsWith("D") && !text.endsWith("F")) {
                        return Value.of(Value.floatToInt(d));
                    }
                } catch (NumberFormatException ignored) {
                    // The default below
                }
            }
            return Value.of(fallback.isUndefined() ? 0 : fallback.asInt());
        });
        STRING.put("float", args -> {
            args.ensureVals(Kind.STRING);
            Value fallback = args.kwargOrPos("default", 1);
            String text = args.pos(0).asString().str().strip();
            try {
                String lower = text.toLowerCase(Locale.ROOT);
                if (lower.matches("[+-]?(inf|infinity)")) return Value.of(lower.startsWith("-") ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY);
                if (lower.matches("[+-]?nan")) return Value.of(Double.NaN);
                if (text.endsWith("d") || text.endsWith("f") || text.endsWith("D") || text.endsWith("F")) throw new NumberFormatException();
                return Value.of(Double.parseDouble(text));
            } catch (NumberFormatException e) {
                return Value.of(fallback.isUndefined() ? 0.0 : fallback.asFloat());
            }
        });
        STRING.put("string", args -> {
            args.ensureVals(Kind.STRING);
            return Value.of(args.pos(0).asString());
        });
        STRING.put("slice", args -> {
            args.ensureCount(1, 4);
            args.ensureVals(2, Kind.STRING, Kind.INTEGER, Kind.INTEGER, Kind.INTEGER);
            long[] s = sliceArgs(args);
            Value input = args.pos(0);
            String text = input.asString().str();
            List<Integer> points = text.codePoints().boxed().toList();
            StringBuilder out = new StringBuilder();
            for (int cp : slice(points, s[0], s[1], s[2])) out.appendCodePoint(cp);
            return derived(out.toString(), input);
        });
        STRING.put("safe", args -> {
            args.ensureVals(Kind.STRING);
            return args.pos(0);
        });
        STRING.put("tojson", Builtins::tojson);
        STRING.put("indent", args -> {
            args.ensureCount(1, 4);
            Value input = args.pos(0);
            Value width = args.kwargOrPos("width", 1);
            boolean first = args.kwargOrPos("first", 2).asBool();
            boolean blank = args.kwargOrPos("blank", 3).asBool();
            if (!input.isString()) throw new RaisedException("indent() first argument must be a string");
            String indent = width.isInt() ? " ".repeat((int) Math.max(0, width.asInt())) : width.isString() ? width.asString().str() : "    ";
            String text = input.asString().str();
            StringBuilder out = new StringBuilder();
            String[] lines = text.split("\n", -1);
            int count = text.endsWith("\n") ? lines.length - 1 : lines.length;
            for (int i = 0; i < count; i++) {
                if (i > 0) out.append('\n');
                if (i == 0 ? first : (!lines[i].isEmpty() || blank)) out.append(indent);
                out.append(lines[i]);
            }
            if (!text.isEmpty() && text.endsWith("\n")) {
                out.append('\n');
                if (blank) out.append(indent);
            }
            return derived(out.toString(), input);
        });
        STRING.put("join", args -> notImplemented("String join builtin not implemented"));
    }
    
    // ---------------------------------------------------------------- arrays
    
    private static Value sameKind(Value like, List<Value> items) {
        return like.isTuple() ? new Value.TupleValue(items) : new Value.ArrayValue(items);
    }
    
    private static Builtin minMax(boolean max) {
        return args -> {
            args.ensureCount(1, 4);
            args.ensureVals(Kind.ARRAY);
            boolean caseSensitive = args.kwargOrPos("case_sensitive", 1).asBool();
            Value attr = args.kwargOrPos("attribute", 2);
            List<Value> items = args.pos(0).asArray();
            if (items.isEmpty()) return Value.undefined();
            Value result = items.getFirst();
            for (Value item : items) {
                Value a = item, b = result;
                if (!attr.isUndefined()) {
                    a = attribute(a, attr, Value.undefined());
                    b = attribute(b, attr, Value.undefined());
                }
                if (compare(normalizeCase(a, caseSensitive), normalizeCase(b, caseSensitive), max ? Compare.GT : Compare.LT)) result = item;
            }
            return result;
        };
    }
    
    static {
        ARRAY.put("default", Builtins::defaultValue);
        ARRAY.put("list", args -> {
            args.ensureVals(Kind.ARRAY);
            return new Value.ArrayValue(new ArrayList<>(args.pos(0).asArray()));
        });
        ARRAY.put("first", args -> {
            args.ensureVals(Kind.ARRAY);
            List<Value> items = args.pos(0).asArray();
            return items.isEmpty() ? Value.undefined() : items.getFirst();
        });
        ARRAY.put("last", args -> {
            args.ensureVals(Kind.ARRAY);
            List<Value> items = args.pos(0).asArray();
            return items.isEmpty() ? Value.undefined() : items.getLast();
        });
        ARRAY.put("length", args -> {
            args.ensureVals(Kind.ARRAY);
            return Value.of(args.pos(0).asArray().size());
        });
        ARRAY.put("slice", args -> {
            args.ensureCount(1, 4);
            args.ensureVals(2, Kind.ARRAY, Kind.INTEGER, Kind.INTEGER, Kind.INTEGER);
            long[] s = sliceArgs(args);
            return sameKind(args.pos(0), slice(args.pos(0).asArray(), s[0], s[1], s[2]));
        });
        ARRAY.put("selectattr", selectOrReject(false, true));
        ARRAY.put("select", selectOrReject(false, false));
        ARRAY.put("rejectattr", selectOrReject(true, true));
        ARRAY.put("reject", selectOrReject(true, false));
        ARRAY.put("sum", args -> {
            args.ensureKwargs("attribute", "start");
            args.ensureCount(1, 3);
            args.ensureVals(Kind.ARRAY);
            Value attr = args.kwargOrPos("attribute", 1);
            Value start = args.kwargOrPos("start", 2);
            boolean isFloat = start.isFloat();
            double sum = start.isUndefined() ? 0.0 : start.asFloat();
            long intSum = start.isUndefined() ? 0 : start.asInt();
            for (Value item : args.pos(0).asArray()) {
                Value v = attr.isUndefined() ? item : attribute(item, attr, Value.undefined());
                if (v.isUndefined() && !attr.isUndefined()) {
                    throw new RaisedException("sum: " + item.type() + " has no attribute '" + attr.asString().str() + "'");
                }
                if (!v.isNumber()) throw new RaisedException("sum: unsupported operand type " + v.type());
                isFloat = isFloat || v.isFloat();
                sum += v.asFloat();
                intSum += v.asInt();
            }
            return isFloat ? Value.of(sum) : Value.of(intSum);
        });
        ARRAY.put("join", args -> {
            args.ensureKwargs("d", "attribute");
            args.ensureCount(1, 3);
            if (!args.pos(0).isArray()) throw new RaisedException("join() first argument must be an array");
            Value delimiterValue = args.kwargOrPos("d", 1);
            Value attr = args.kwargOrPos("attribute", 2);
            List<Value> items = args.pos(0).asArray();
            JString delimiter = delimiterValue.isUndefined() ? new JString() : delimiterValue.asString();
            JString out = new JString();
            for (int i = 0; i < items.size(); i++) {
                Value item = items.get(i);
                if (!attr.isUndefined()) item = attribute(item, attr, Value.undefined());
                if (!item.isString() && !item.isNumber()) throw new RaisedException("join() can only join arrays of strings or numerics");
                out.append(item.asString());
                if (i < items.size() - 1) out.append(delimiter.copy());
            }
            return Value.of(out);
        });
        ARRAY.put("string", args -> {
            args.ensureVals(Kind.ARRAY);
            if (args.ctx.stats) Value.markUsed(args.pos(0), true, 0);
            return Value.of(args.pos(0).asString());
        });
        ARRAY.put("tojson", Builtins::tojson);
        ARRAY.put("map", args -> {
            args.ensureCount(2);
            Value input = args.pos(0);
            if (!input.isArray()) throw new RaisedException("map: first argument must be an array");
            List<Value> out = new ArrayList<>();
            if (!args.values.get(1).isKwarg()) {
                Value filter = args.pos(1);
                if (!filter.isString()) throw new RaisedException("map: filter name must be a string");
                for (Value item : input.asArray()) {
                    Args filterArgs = new Args(args.ctx);
                    for (int i = 2; i < args.count(); i++) filterArgs.add(args.values.get(i));
                    out.add(applyFilter(args.ctx, filter.asString().str(), item, filterArgs));
                }
                return sameKind(input, out);
            }
            Value attr = args.kwargOrPos("attribute", 1);
            Value fallback = args.kwarg("default", Value.undefined());
            for (Value item : input.asArray()) out.add(attribute(item, attr, fallback));
            return sameKind(input, out);
        });
        ARRAY.put("append", args -> {
            args.ensureCount(2);
            if (!(args.pos(0) instanceof Value.ArrayValue array)) throw new RaisedException("append: first argument must be an array");
            array.add(args.pos(1));
            return array;
        });
        ARRAY.put("pop", args -> {
            args.ensureCount(1, 2);
            args.ensureVals(1, Kind.ARRAY, Kind.INTEGER);
            if (args.count() > 1) args.ensure(args.pos(1), Kind.INTEGER);
            long index = args.count() == 2 ? args.pos(1).asInt() : -1;
            return ((Value.ArrayValue) args.pos(0)).popAt(index);
        });
        ARRAY.put("sort", args -> {
            args.ensureCount(1, 4);
            if (!args.pos(0).isArray()) throw new RaisedException("sort: first argument must be an array");
            Value input = args.pos(0);
            boolean reverse = args.kwargOrPos("reverse", 1).asBool();
            boolean caseSensitive = args.kwargOrPos("case_sensitive", 2).asBool();
            Value attr = args.kwargOrPos("attribute", 3);
            List<Value> items = new ArrayList<>(input.asArray());
            items.sort((a, b) -> {
                Value x = a, y = b;
                if (!attr.isUndefined()) {
                    x = attribute(a, attr, Value.undefined());
                    y = attribute(b, attr, Value.undefined());
                }
                x = normalizeCase(x, caseSensitive);
                y = normalizeCase(y, caseSensitive);
                Compare op = reverse ? Compare.GT : Compare.LT;
                if (compare(x, y, op)) return -1;
                if (compare(y, x, op)) return 1;
                return 0;
            });
            return sameKind(input, items);
        });
        ARRAY.put("reverse", args -> {
            args.ensureVals(Kind.ARRAY);
            List<Value> items = new ArrayList<>(args.pos(0).asArray());
            Collections.reverse(items);
            return sameKind(args.pos(0), items);
        });
        ARRAY.put("min", minMax(false));
        ARRAY.put("max", minMax(true));
        ARRAY.put("unique", args -> {
            args.ensureCount(1, 3);
            args.ensureVals(Kind.ARRAY);
            boolean caseSensitive = args.kwargOrPos("case_sensitive", 1).asBool();
            Value attr = args.kwargOrPos("attribute", 2);
            List<Value> result = new ArrayList<>();
            List<Value> seen = new ArrayList<>();
            for (Value item : args.pos(0).asArray()) {
                Value key = attr.isUndefined() ? item : attribute(item, attr, Value.undefined());
                key = normalizeCase(key, caseSensitive);
                boolean duplicate = false;
                for (Value s : seen) {
                    if (compare(s, key, Compare.EQ)) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    seen.add(key);
                    result.add(item);
                }
            }
            return new Value.ArrayValue(result);
        });
    }
    
    // ---------------------------------------------------------------- objects, none and undefined
    
    static {
        OBJECT.put("get", args -> {
            args.ensureCount(2, 3);
            if (!(args.pos(0) instanceof Value.ObjectValue object)) throw new RaisedException("get: first argument must be an object");
            if (!args.pos(1).isString()) throw new RaisedException("get: second argument must be a string (key)");
            Value fallback = args.count() == 3 ? args.pos(2) : Value.NONE;
            Value found = object.find(args.pos(1));
            return found != null ? found : fallback;
        });
        Builtin keys = args -> {
            args.ensureVals(Kind.OBJECT);
            List<Value> out = new ArrayList<>();
            for (Value.Key key : args.pos(0).asObject().keySet()) out.add(key.value);
            return new Value.ArrayValue(out);
        };
        OBJECT.put("keys", keys);
        OBJECT.put("list", keys);
        OBJECT.put("values", args -> {
            args.ensureVals(Kind.OBJECT);
            return new Value.ArrayValue(new ArrayList<>(args.pos(0).asObject().values()));
        });
        OBJECT.put("items", args -> {
            args.ensureVals(Kind.OBJECT);
            List<Value> out = new ArrayList<>();
            for (Map.Entry<Value.Key, Value> e : args.pos(0).asObject().entrySet()) out.add(Value.TupleValue.pair(e.getKey().value, e.getValue()));
            return new Value.ArrayValue(out);
        });
        OBJECT.put("string", args -> {
            args.ensureVals(Kind.OBJECT);
            if (args.ctx.stats) Value.markUsed(args.pos(0), true, 0);
            return Value.of(args.pos(0).asString());
        });
        OBJECT.put("length", args -> {
            args.ensureVals(Kind.OBJECT);
            return Value.of(args.pos(0).asObject().size());
        });
        OBJECT.put("tojson", args -> {
            args.ensureVals(Kind.OBJECT);
            return tojson(args);
        });
        OBJECT.put("dictsort", args -> {
            Value input = args.pos(0);
            boolean caseSensitive = args.kwargOrPos("case_sensitive", 1).asBool();
            Value by = args.kwargOrPos("by", 2);
            boolean reverse = args.kwargOrPos("reverse", 3).asBool();
            int index = by.isString() && by.asString().str().equals("value") ? 1 : 0;
            List<Value> items = new ArrayList<>();
            for (Map.Entry<Value.Key, Value> e : input.asObject().entrySet()) items.add(Value.TupleValue.pair(e.getKey().value, e.getValue()));
            items.sort((a, b) -> {
                Value x = normalizeCase(a.asArray().get(index), caseSensitive);
                Value y = normalizeCase(b.asArray().get(index), caseSensitive);
                Compare op = reverse ? Compare.GT : Compare.LT;
                if (compare(x, y, op)) return -1;
                if (compare(y, x, op)) return 1;
                return 0;
            });
            return new Value.ArrayValue(items);
        });
        OBJECT.put("join", args -> notImplemented("object join not implemented"));
        
        Builtin none = args -> Value.of("None");
        Builtin emptyArray = args -> new Value.ArrayValue();
        NONE.put("default", Builtins::defaultValue);
        NONE.put("tojson", Builtins::tojson);
        NONE.put("string", none);
        NONE.put("safe", none);
        for (String name : List.of("items", "map", "reject", "rejectattr", "select", "selectattr", "unique")) NONE.put(name, emptyArray);
        
        Builtin emptyString = args -> Value.of("");
        Builtin emptyStringNoArgs = args -> {
            args.ensureKwargs();
            args.ensureCount(1, 1);
            return Value.of("");
        };
        Builtin undefined = args -> Value.undefined();
        Builtin zero = args -> Value.of(0);
        UNDEFINED.put("default", Builtins::defaultValue);
        for (String name : List.of("capitalize", "lower", "title", "upper")) UNDEFINED.put(name, emptyStringNoArgs);
        for (String name : List.of("first", "last", "max", "min")) UNDEFINED.put(name, undefined);
        for (String name : List.of("items", "list", "map", "reject", "rejectattr", "reverse", "select", "selectattr", "sort", "unique")) {
            UNDEFINED.put(name, emptyArray);
        }
        for (String name : List.of("replace", "safe", "string", "truncate")) UNDEFINED.put(name, emptyString);
        for (String name : List.of("length", "sum", "wordcount")) UNDEFINED.put(name, zero);
        UNDEFINED.put("join", args -> {
            args.ensureKwargs("d", "attribute");
            args.ensureCount(1, 3);
            return Value.of("");
        });
        UNDEFINED.put("strip", args -> {
            args.ensureKwargs("chars");
            args.ensureCount(1, 2);
            return Value.of("");
        });
    }
    
}
