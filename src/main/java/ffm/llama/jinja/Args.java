package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/** The arguments of a call, positional and keyword, as llama.cpp's func_args */
final class Args {
    
    final Context ctx;
    final List<Value> values;
    String name = "";
    
    Args(Context ctx) {
        this(ctx, new ArrayList<>());
    }
    
    private Args(Context ctx, List<Value> values) {
        this.ctx = ctx;
        this.values = values;
    }
    
    Args copy(String name) {
        Args copy = new Args(ctx, new ArrayList<>(values));
        copy.name = name;
        return copy;
    }
    
    Args add(Value value) {
        values.add(value);
        return this;
    }
    
    int count() {
        return values.size();
    }
    
    Value kwarg(String key, Value fallback) {
        for (Value value : values) if (value instanceof Value.KwargValue k && k.key.equals(key)) return k.value;
        return fallback;
    }
    
    Value kwargOrPos(String key, int pos) {
        Value value = kwarg(key, Value.undefined());
        if (value.isUndefined() && pos < count() && !values.get(pos).isKwarg()) return values.get(pos);
        return value;
    }
    
    Value pos(int pos) {
        if (count() > pos) return values.get(pos);
        throw new RaisedException("Function '" + name + "' expected at least " + (pos + 1) + " arguments, got " + count());
    }
    
    Value pos(int pos, Value fallback) {
        return count() > pos ? values.get(pos) : fallback;
    }
    
    void ensureKwargs(String... names) {
        Set<String> allowed = Set.of(names);
        for (Value value : values) {
            if (value instanceof Value.KwargValue k && !allowed.contains(k.key)) {
                throw new RaisedException("Function '" + name + "' got an unexpected keyword argument '" + k.key + "'");
            }
        }
    }
    
    void ensureCount(int min, int max) {
        int n = count();
        if (n < min || n > max) {
            throw new TemplateException("Function '" + name + "' expected between " + min + " and " + max + " arguments, got " + n);
        }
    }
    
    void ensureCount(int min) {
        ensureCount(min, 999);
    }
    
    void ensure(Value value, Value.Kind... kinds) {
        for (Value.Kind kind : kinds) {
            if (value.kind == kind || (kind == Value.Kind.ARRAY && value.kind == Value.Kind.TUPLE)) return;
        }
        throw new TemplateException("Function '" + name + "' expected value of type " + kinds[0] + ", got " + value.type());
    }
    
    /** Check the count and the types of the leading arguments; a null kind is optional and unchecked */
    void ensureVals(Value.Kind... kinds) {
        ensureVals(kinds.length, kinds);
    }
    
    void ensureVals(int required, Value.Kind... kinds) {
        ensureCount(required);
        for (int i = 0; i < required && i < count(); i++) ensure(values.get(i), kinds[i]);
    }
}
