package ffm.llama.jinja;

import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** A scope of variables, with its parent scopes */
final class Context {
    
    final String source;
    final ZonedDateTime now;
    int macroDepth;
    boolean stats;
    private final Context parent;
    private final Value.ObjectValue env = new Value.ObjectValue();
    
    Context(String source, ZonedDateTime now) {
        this.source = source;
        this.now = now;
        this.parent = null;
        env.hasBuiltins = false;
        env.insert("true", Value.TRUE);
        env.insert("True", Value.TRUE);
        env.insert("false", Value.FALSE);
        env.insert("False", Value.FALSE);
        env.insert("none", Value.NONE);
        env.insert("None", Value.NONE);
    }
    
    Context(Context parent) {
        this.source = parent.source;
        this.now = parent.now;
        this.macroDepth = parent.macroDepth;
        this.stats = parent.stats;
        this.parent = parent;
        env.hasBuiltins = false;
    }
    
    /** A copy of every variable visible here, without the parents */
    Context snapshot() {
        List<Context> chain = new ArrayList<>();
        for (Context c = this; c != null; c = c.parent) chain.add(c);
        Context copy = new Context(source, now);
        copy.macroDepth = macroDepth;
        copy.stats = stats;
        for (int i = chain.size() - 1; i >= 0; i--) {
            for (Map.Entry<Value.Key, Value> e : chain.get(i).env.entries.entrySet()) copy.env.insert(e.getKey().value, e.getValue());
        }
        return copy;
    }
    
    Value find(Value key) {
        for (Context c = this; c != null; c = c.parent) {
            Value v = c.env.find(key);
            if (v != null) return v;
        }
        return null;
    }
    
    Value get(String name) {
        Value v = find(Value.of(name));
        return v != null ? v : Value.undefined(name);
    }
    
    void set(String name, Value value) {
        env.insert(name, value);
    }
    
    void set(Value name, Value value) {
        env.insert(name, value);
    }
}
