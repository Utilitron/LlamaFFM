package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** A value in a template, with the types and rules of llama.cpp's jinja engine */
abstract class Value {
    
    enum Kind { INTEGER, REAL, STRING, BOOLEAN, ARRAY, TUPLE, OBJECT, NONE, UNDEFINED, FUNCTION, KEYWORD }
    
    interface Builtin {
        Value apply(Args args);
    }
    
    final Kind kind;
    
    Value(Kind kind) {
        this.kind = kind;
    }
    
    // What a render in stats mode did with this value, for finding a template's capabilities
    boolean used;
    java.util.Set<String> ops;
    
    private boolean shared() {
        return this == NONE || this == TRUE || this == FALSE;
    }
    
    void op(String name) {
        if (shared()) return;
        if (ops == null) ops = new java.util.HashSet<>();
        ops.add(name);
    }
    
    boolean hasOp(String name) {
        return ops != null && ops.contains(name);
    }
    
    static void markUsed(Value value, boolean deep, int depth) {
        if (!value.shared()) value.used = true;
        if (!deep) return;
        if ((value.isArray() || value.isObject()) && depth >= Template.RECURSION_LIMIT) {
            throw new TemplateException("value is nested more than " + Template.RECURSION_LIMIT + " levels deep");
        }
        if (value.isArray()) {
            for (Value item : value.asArray()) markUsed(item, true, depth + 1);
        } else if (value.isObject()) {
            for (Map.Entry<Key, Value> e : value.asObject().entrySet()) {
                markUsed(e.getKey().value, true, depth + 1);
                markUsed(e.getValue(), true, depth + 1);
            }
        }
    }
    
    /** A copy of a value from the template's tree, so that stats never touch the shared tree */
    static Value fresh(Value value) {
        if (value instanceof StrValue s) return of(s.value.copy());
        if (value instanceof IntValue i) return new IntValue(i.value);
        if (value instanceof FloatValue f) return new FloatValue(f.value);
        if (value instanceof BoolValue b) return new BoolValue(b.value);
        return value;
    }
    
    abstract String type();
    
    long asInt() { throw typeError("is not an int value"); }
    double asFloat() { throw typeError("is not a float value"); }
    JString asString() { throw typeError("is not a string value"); }
    boolean asBool() { throw typeError("is not a bool value"); }
    List<Value> asArray() { throw typeError("is not an array value"); }
    Map<Key, Value> asObject() { throw typeError("is not an object value"); }
    Value invoke(Args args) { throw typeError("is not a function value"); }
    Map<String, Builtin> builtins() { throw typeError("has no builtins"); }
    boolean isNumeric() { return false; }
    boolean isHashable() { return false; }
    boolean isImmutable() { return true; }
    
    abstract boolean equivalent(Value other);
    
    boolean nonequal(Value other) {
        return !equivalent(other);
    }
    
    String repr() {
        return asString().str();
    }
    
    final boolean isNone() { return kind == Kind.NONE; }
    final boolean isUndefined() { return kind == Kind.UNDEFINED; }
    final boolean isInt() { return kind == Kind.INTEGER; }
    final boolean isFloat() { return kind == Kind.REAL; }
    final boolean isBool() { return kind == Kind.BOOLEAN; }
    final boolean isString() { return kind == Kind.STRING; }
    final boolean isArray() { return kind == Kind.ARRAY || kind == Kind.TUPLE; }
    final boolean isTuple() { return kind == Kind.TUPLE; }
    final boolean isObject() { return kind == Kind.OBJECT; }
    final boolean isFunction() { return kind == Kind.FUNCTION; }
    final boolean isKwarg() { return kind == Kind.KEYWORD; }
    
    /** An int or a float, not a bool */
    final boolean isNumber() { return isInt() || isFloat(); }
    
    RuntimeException typeError(String expected) {
        return new TemplateException(type() + " " + expected);
    }
    
    static long floatToInt(double v) {
        if (Double.isNaN(v)) return 0;
        if (v >= 9223372036854775808.0) return Long.MAX_VALUE;
        if (v <= -9223372036854775808.0) return Long.MIN_VALUE;
        return (long) v;
    }
    
    // ---------------------------------------------------------------- factories
    
    static final Value NONE = new NoneValue();
    static final Value TRUE = new BoolValue(true);
    static final Value FALSE = new BoolValue(false);
    
    static Value of(boolean value) { return value ? TRUE : FALSE; }
    static Value of(long value) { return new IntValue(value); }
    static Value of(double value) { return new FloatValue(value); }
    static Value of(String value) { return new StrValue(new JString(value)); }
    static Value of(JString value) { return new StrValue(value); }
    static Value undefined() { return new UndefinedValue(""); }
    static Value undefined(String hint) { return new UndefinedValue(hint); }
    
    /** A JSON value from {@link ffm.llama.json.Json}, or plain Java maps, lists, strings, numbers and booleans */
    static Value fromJava(Object value, int mark, int depth) {
        if (value == null || value == ffm.llama.json.Json.NULL) return NONE;
        if (value instanceof Value v) return v;
        if (value instanceof Boolean b) return of(b);
        if (value instanceof Integer || value instanceof Long || value instanceof Short || value instanceof Byte) return of(((Number) value).longValue());
        if (value instanceof java.math.BigInteger big) return big.bitLength() < 64 ? of(big.longValue()) : of(big.doubleValue());
        if (value instanceof Number n) return of(n.doubleValue());
        if (value instanceof CharSequence s) return new StrValue(new JString(s.toString(), mark));
        if (depth >= Template.RECURSION_LIMIT) throw new TemplateException("JSON is nested more than " + Template.RECURSION_LIMIT + " levels deep");
        if (value instanceof Map<?, ?> map) {
            ObjectValue object = new ObjectValue();
            for (Map.Entry<?, ?> entry : map.entrySet()) object.insert(of(String.valueOf(entry.getKey())), fromJava(entry.getValue(), mark, depth + 1));
            return object;
        }
        if (value instanceof Iterable<?> list) {
            ArrayValue array = new ArrayValue();
            for (Object item : list) array.items.add(fromJava(item, mark, depth + 1));
            return array;
        }
        if (value instanceof Object[] list) return fromJava(java.util.Arrays.asList(list), mark, depth);
        throw new TemplateException("Unsupported value type " + value.getClass().getName());
    }
    
    static void markInput(Value value, int mark, int depth) {
        if (value instanceof StrValue s) {
            s.value.markInput(mark);
            return;
        }
        if ((value.isArray() || value.isObject()) && depth >= Template.RECURSION_LIMIT) {
            throw new TemplateException("value is nested more than " + Template.RECURSION_LIMIT + " levels deep");
        }
        if (value.isArray()) for (Value item : value.asArray()) markInput(item, mark, depth + 1);
        else if (value.isObject()) for (Value item : value.asObject().values()) markInput(item, mark, depth + 1);
    }
    
    // ---------------------------------------------------------------- object keys
    
    /** A value as a key of an object, equal by the engine's equivalence */
    static final class Key {
        final Value value;
        private final int hash;
        
        Key(Value value) {
            if (!value.isImmutable() || !value.isHashable()) throw new TemplateException("Object key of unhashable type: " + value.type());
            this.value = value;
            this.hash = hashOf(value);
        }
        
        private static int hashOf(Value value) {
            if (value.isNumeric()) {
                double f = value.asFloat();
                long i = value.asInt();
                return (double) i == f ? Long.hashCode(i) : Double.hashCode(f);
            }
            if (value.isString()) return value.asString().str().hashCode();
            if (value.isArray()) {
                int h = 7;
                for (Value item : value.asArray()) h = h * 31 + hashOf(item);
                return h;
            }
            if (value.isObject()) {
                int h = 11;
                for (Map.Entry<Key, Value> e : value.asObject().entrySet()) h = h * 31 + e.getKey().hash * 17 + hashOf(e.getValue());
                return h;
            }
            return value.kind.hashCode();
        }
        
        @Override
        public boolean equals(Object other) {
            return other instanceof Key k && hash == k.hash && value.equivalent(k.value);
        }
        
        @Override
        public int hashCode() {
            return hash;
        }
    }
    
    // ---------------------------------------------------------------- types
    
    static final class IntValue extends Value {
        final long value;
        final double asFloat;
        
        IntValue(long value) {
            super(Kind.INTEGER);
            this.value = value;
            double f = (double) value;
            this.asFloat = floatToInt(f) != value ? (value < 0 ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY) : f;
        }
        
        String type() { return "Integer"; }
        long asInt() { return value; }
        double asFloat() { return asFloat; }
        JString asString() { return new JString(Long.toString(value)); }
        boolean asBool() { return value != 0; }
        boolean isNumeric() { return true; }
        boolean isHashable() { return true; }
        Map<String, Builtin> builtins() { return Builtins.INT; }
        boolean equivalent(Value o) { return o.isNumeric() && value == o.asInt() && asFloat == o.asFloat(); }
        boolean nonequal(Value o) { return !(kind == o.kind && value == o.asInt()); }
    }
    
    static final class FloatValue extends Value {
        final double value;
        final long asInt;
        
        FloatValue(double value) {
            super(Kind.REAL);
            this.value = value;
            this.asInt = Double.isFinite(value) ? floatToInt(value) : 0;
        }
        
        String type() { return "Float"; }
        long asInt() { return asInt; }
        double asFloat() { return value; }
        JString asString() { return new JString(Builtins.floatRepr(value)); }
        boolean asBool() { return value != 0.0; }
        boolean isNumeric() { return true; }
        boolean isHashable() { return true; }
        Map<String, Builtin> builtins() { return Builtins.FLOAT; }
        boolean equivalent(Value o) { return o.isNumeric() && asInt == o.asInt() && value == o.asFloat(); }
        boolean nonequal(Value o) { return !(kind == o.kind && value == o.asFloat()); }
    }
    
    static final class BoolValue extends Value {
        final boolean value;
        
        BoolValue(boolean value) {
            super(Kind.BOOLEAN);
            this.value = value;
        }
        
        String type() { return "Boolean"; }
        long asInt() { return value ? 1 : 0; }
        double asFloat() { return value ? 1 : 0; }
        boolean asBool() { return value; }
        JString asString() { return new JString(value ? "True" : "False"); }
        boolean isNumeric() { return true; }
        boolean isHashable() { return true; }
        Map<String, Builtin> builtins() { return Builtins.BOOL; }
        boolean equivalent(Value o) { return o.isNumeric() && asInt() == o.asInt() && asFloat() == o.asFloat(); }
        boolean nonequal(Value o) { return !(kind == o.kind && asInt() == o.asInt()); }
    }
    
    static final class StrValue extends Value {
        final JString value;
        
        StrValue(JString value) {
            super(Kind.STRING);
            this.value = value;
        }
        
        String type() { return "String"; }
        JString asString() { return value.copy(); }
        boolean asBool() { return !value.isEmpty(); }
        boolean isHashable() { return true; }
        Map<String, Builtin> builtins() { return Builtins.STRING; }
        boolean equivalent(Value o) { return kind == o.kind && value.str().equals(((StrValue) o).value.str()); }
        
        String repr() {
            StringBuilder out = new StringBuilder();
            for (JString.Part part : value.parts) {
                out.append(part.isInput() ? "INPUT(" + part.mark() + "): " : "TMPL:  ").append(part.text()).append('\n');
            }
            return out.toString();
        }
    }
    
    static class ArrayValue extends Value {
        final List<Value> items;
        
        ArrayValue() {
            this(new ArrayList<>());
        }
        
        ArrayValue(List<Value> items) {
            this(Kind.ARRAY, items);
        }
        
        ArrayValue(Kind kind, List<Value> items) {
            super(kind);
            this.items = items;
        }
        
        String type() { return "Array"; }
        boolean isImmutable() { return false; }
        List<Value> asArray() { return items; }
        boolean asBool() { return !items.isEmpty(); }
        Map<String, Builtin> builtins() { return Builtins.ARRAY; }
        
        void add(Value value) {
            if (isImmutable()) throw new TemplateException("Attempting to modify immutable type");
            items.add(value);
        }
        
        Value popAt(long index) {
            if (isImmutable()) throw new TemplateException("Attempting to modify immutable type");
            if (index < 0) index += items.size();
            if (index < 0 || index >= items.size()) {
                throw new TemplateException("Index " + index + " out of bounds for array of size " + items.size());
            }
            return items.remove((int) index);
        }
        
        JString asString() {
            boolean tuple = isImmutable();
            StringBuilder out = new StringBuilder(tuple ? "(" : "[");
            for (int i = 0; i < items.size(); i++) {
                if (i > 0) out.append(", ");
                out.append(Builtins.stringRepr(items.get(i)));
            }
            if (tuple && items.size() == 1) out.append(',');
            out.append(tuple ? ")" : "]");
            return new JString(out.toString());
        }
        
        boolean isHashable() {
            for (Value item : items) if (!item.isImmutable() || !item.isHashable()) return false;
            return true;
        }
        
        boolean equivalent(Value o) {
            if (kind != o.kind || !isHashable() || !o.isHashable()) return false;
            List<Value> other = o.asArray();
            if (items.size() != other.size()) return false;
            for (int i = 0; i < items.size(); i++) if (!items.get(i).equivalent(other.get(i))) return false;
            return true;
        }
    }
    
    static final class TupleValue extends ArrayValue {
        TupleValue(List<Value> items) {
            super(Kind.TUPLE, items);
        }
        
        static TupleValue pair(Value a, Value b) {
            List<Value> items = new ArrayList<>(2);
            items.add(a);
            items.add(b);
            return new TupleValue(items);
        }
        
        String type() { return "Tuple"; }
        boolean isImmutable() { return true; }
    }
    
    static final class ObjectValue extends Value {
        final LinkedHashMap<Key, Value> entries = new LinkedHashMap<>();
        boolean hasBuiltins = true;
        
        ObjectValue() {
            super(Kind.OBJECT);
        }
        
        String type() { return "Object"; }
        boolean isImmutable() { return false; }
        Map<Key, Value> asObject() { return entries; }
        boolean asBool() { return !entries.isEmpty(); }
        Map<String, Builtin> builtins() { return hasBuiltins ? Builtins.OBJECT : Collections.emptyMap(); }
        
        void insert(Value key, Value value) {
            entries.put(new Key(key), value);
        }
        
        void insert(String key, Value value) {
            insert(of(key), value);
        }
        
        Value find(Value key) {
            return entries.get(new Key(key));
        }
        
        boolean hasKey(Value key) {
            return entries.containsKey(new Key(key));
        }
        
        JString asString() {
            StringBuilder out = new StringBuilder("{");
            int i = 0;
            for (Map.Entry<Key, Value> e : entries.entrySet()) {
                if (i++ > 0) out.append(", ");
                out.append(Builtins.stringRepr(e.getKey().value)).append(": ").append(Builtins.stringRepr(e.getValue()));
            }
            return new JString(out.append('}').toString());
        }
        
        boolean isHashable() {
            for (Value item : entries.values()) if (!item.isImmutable() || !item.isHashable()) return false;
            return true;
        }
        
        boolean equivalent(Value o) {
            if (kind != o.kind || !isHashable() || !o.isHashable()) return false;
            Map<Key, Value> other = o.asObject();
            if (entries.size() != other.size()) return false;
            var a = entries.entrySet().iterator();
            var b = other.entrySet().iterator();
            while (a.hasNext()) {
                var x = a.next();
                var y = b.next();
                if (!x.getKey().value.equivalent(y.getKey().value) || !x.getValue().equivalent(y.getValue())) return false;
            }
            return true;
        }
    }
    
    static final class NoneValue extends Value {
        NoneValue() {
            super(Kind.NONE);
        }
        
        String type() { return "None"; }
        boolean asBool() { return false; }
        JString asString() { return new JString("None"); }
        String repr() { return "None"; }
        boolean isHashable() { return true; }
        Map<String, Builtin> builtins() { return Builtins.NONE; }
        boolean equivalent(Value o) { return o.kind == kind; }
    }
    
    static final class UndefinedValue extends Value {
        final String hint;
        
        UndefinedValue(String hint) {
            super(Kind.UNDEFINED);
            this.hint = hint;
        }
        
        String type() { return hint.isEmpty() ? "Undefined" : "Undefined (hint: '" + hint + "')"; }
        boolean asBool() { return false; }
        String repr() { return type(); }
        Map<String, Builtin> builtins() { return Builtins.UNDEFINED; }
        boolean equivalent(Value o) { return o.isUndefined(); }
    }
    
    static final class FuncValue extends Value {
        final String name;
        final Builtin function;
        final Value self;
        
        FuncValue(String name, Builtin function, Value self) {
            super(Kind.FUNCTION);
            this.name = name;
            this.function = function;
            this.self = self;
        }
        
        String type() { return "Function"; }
        boolean asBool() { return true; }
        String repr() { return "Function<" + name + ">(" + (self != null ? self.repr() : "") + ")"; }
        Map<String, Builtin> builtins() { return Collections.emptyMap(); }
        
        Value invoke(Args args) {
            Args call = args.copy(name);
            if (self != null) call.values.addFirst(self);
            return function.apply(call);
        }
        
        boolean equivalent(Value o) {
            return o instanceof FuncValue f && f.function == function && Objects.equals(f.self, self);
        }
    }
    
    static final class KwargValue extends Value {
        final String key;
        final Value value;
        
        KwargValue(String key, Value value) {
            super(Kind.KEYWORD);
            this.key = key;
            this.value = value;
        }
        
        String type() { return "KwArg"; }
        String repr() { return type(); }
        boolean isHashable() { return true; }
        boolean equivalent(Value o) { return o instanceof KwargValue k && k.key.equals(key) && k.value.equivalent(value); }
    }
}
