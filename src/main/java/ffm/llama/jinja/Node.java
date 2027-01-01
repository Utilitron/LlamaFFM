package ffm.llama.jinja;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/** A node of a parsed template. The tree is shared between renders, so nodes keep no state */
abstract class Node {
    
    int pos;
    
    abstract String type();
    
    Value run(Context ctx) {
        throw new TemplateException("cannot exec " + type());
    }
    
    /** Signals for break and continue, which pass through error handling */
    static final class BreakSignal extends RuntimeException {
        private static final long serialVersionUID = 1L;
        
        BreakSignal() { super(null, null, false, false); }
    }
    
    static final class ContinueSignal extends RuntimeException {
        private static final long serialVersionUID = 1L;
        
        ContinueSignal() { super(null, null, false, false); }
    }
    
    /** An error that already says where it happened */
    static final class RethrownException extends TemplateException {
        private static final long serialVersionUID = 1L;
        
        RethrownException(String message, Throwable cause) { super(message, cause); }
    }
    
    static final class NotImplementedException extends TemplateException {
        private static final long serialVersionUID = 1L;
        
        NotImplementedException(String message) { super("NotImplemented: " + message); }
    }
    
    final Value execute(Context ctx) {
        try {
            return run(ctx);
        } catch (BreakSignal | ContinueSignal | RethrownException | NotImplementedException e) {
            throw e;
        } catch (RuntimeException e) {
            String message;
            if (ctx.source == null || ctx.source.isEmpty()) {
                message = "\nError executing " + type() + " at position " + pos + ": " + e.getMessage();
            } else {
                message = "\n------------\nWhile executing " + type() + " at " + lineColumn(ctx.source, pos) + " in source:\n"
                        + TemplateException.peek(ctx.source, pos) + "\nError: " + e.getMessage();
            }
            throw new RethrownException(message, e);
        } catch (StackOverflowError e) {
            throw new RethrownException("\nError executing " + type() + ": the template recursed too deeply", e);
        }
    }
    
    private static String lineColumn(String source, int pos) {
        int line = 1, column = 1;
        for (int i = 0; i < pos && i < source.length(); i++) {
            if (source.charAt(i) == '\n') {
                line++;
                column = 1;
            } else {
                column++;
            }
        }
        return "line " + line + ", column " + column;
    }
    
    static JString runAll(List<Node> nodes, Context ctx) {
        List<Value> out = new ArrayList<>();
        for (Node node : nodes) out.add(node.execute(ctx));
        JString text = new JString();
        gather(new Value.ArrayValue(out), text, 0);
        return text;
    }
    
    /** Turn what statements produced into text: strings, numbers and booleans, and arrays of them */
    static void gather(Value value, JString out, int depth) {
        if (value instanceof Value.StrValue s) {
            out.append(s.value);
        } else if (value.isInt() || value.isFloat() || value.isBool()) {
            out.append(value.asString());
        } else if (value.isArray()) {
            if (depth >= Template.RECURSION_LIMIT) throw new TemplateException("value is nested more than " + Template.RECURSION_LIMIT + " levels deep");
            for (Value item : value.asArray()) gather(item, out, depth + 1);
        }
    }
    
    // ---------------------------------------------------------------- statements
    
    static final class Program extends Node {
        final List<Node> body;
        Program(List<Node> body) { this.body = body; }
        String type() { return "Program"; }
    }
    
    static final class If extends Node {
        final Node test;
        final List<Node> body, alternate;
        
        If(Node test, List<Node> body, List<Node> alternate) {
            this.test = test;
            this.body = body;
            this.alternate = alternate;
        }
        
        String type() { return "If"; }
        
        Value run(Context ctx) {
            return Value.of(runAll(test.execute(ctx).asBool() ? body : alternate, ctx));
        }
    }
    
    static final class For extends Node {
        final Node loopVar, iterable;
        final List<Node> body, otherwise;
        
        For(Node loopVar, Node iterable, List<Node> body, List<Node> otherwise) {
            this.loopVar = loopVar;
            this.iterable = iterable;
            this.body = body;
            this.otherwise = otherwise;
        }
        
        String type() { return "For"; }
        
        Value run(Context ctx) {
            Context scope = new Context(ctx);
            Node iterExpr = iterable instanceof Select s ? s.lhs : iterable;
            Node testExpr = iterable instanceof Select s ? s.test : null;
            Value iterated = iterExpr.execute(scope);
            if (ctx.stats) {
                Value.markUsed(iterated, false, 0);
                iterated.op("array_access");
            }
            if (iterated.isUndefined()) iterated = new Value.ArrayValue();
            if (!iterated.isArray() && !iterated.isObject() && !iterated.isString()) {
                throw new TemplateException("Expected iterable or object type in for loop: got " + iterated.type());
            }
            if (iterated.isString()) {
                List<Value> chars = new ArrayList<>();
                iterated.asString().str().codePoints().forEach(cp -> chars.add(Value.of(new String(Character.toChars(cp)))));
                iterated = new Value.ArrayValue(chars);
            }
            
            List<Value> items = new ArrayList<>();
            boolean object = iterated.isObject();
            if (object) {
                for (Map.Entry<Value.Key, Value> e : iterated.asObject().entrySet()) items.add(Value.TupleValue.pair(e.getKey().value, e.getValue()));
            } else {
                items.addAll(iterated.asArray());
            }
            if (ctx.stats) {
                Value.markUsed(iterated, false, 0);
                iterated.op(object ? "object_access" : "array_access");
            }
            
            List<Value> filtered = new ArrayList<>();
            List<Consumer<Context>> updates = new ArrayList<>();
            for (Value item : items) {
                Value current = item;
                Consumer<Context> update;
                if (loopVar instanceof Identifier id) {
                    if (object) current = item.asArray().getFirst();
                    Value bound = current;
                    update = c -> c.set(id.name, bound);
                } else if (loopVar instanceof TupleLiteral tuple) {
                    if (!current.isArray()) throw new TemplateException("Cannot unpack non-iterable type: " + current.type());
                    List<Value> values = current.asArray();
                    if (tuple.items.size() != values.size()) {
                        throw new TemplateException("Too " + (tuple.items.size() > values.size() ? "few" : "many") + " items to unpack");
                    }
                    update = c -> {
                        for (int j = 0; j < tuple.items.size(); j++) {
                            if (!(tuple.items.get(j) instanceof Identifier name)) {
                                throw new TemplateException("Cannot unpack non-identifier type: " + tuple.items.get(j).type());
                            }
                            c.set(name.name, values.get(j));
                        }
                    };
                } else {
                    throw new TemplateException("Invalid loop variable(s): " + loopVar.type());
                }
                if (testExpr != null) {
                    Context testScope = new Context(scope);
                    update.accept(testScope);
                    if (!testExpr.execute(testScope).asBool()) continue;
                }
                filtered.add(current);
                updates.add(update);
            }
            
            List<Value> result = new ArrayList<>();
            boolean noIteration = true;
            int n = filtered.size();
            for (int i = 0; i < n; i++) {
                Context loopScope = new Context(scope);
                Value.ObjectValue loop = new Value.ObjectValue();
                loop.hasBuiltins = false;
                loop.insert("index", Value.of(i + 1));
                loop.insert("index0", Value.of(i));
                loop.insert("revindex", Value.of(n - i));
                loop.insert("revindex0", Value.of(n - i - 1));
                loop.insert("first", Value.of(i == 0));
                loop.insert("last", Value.of(i == n - 1));
                loop.insert("length", Value.of(n));
                loop.insert("previtem", i > 0 ? filtered.get(i - 1) : Value.undefined("previtem"));
                loop.insert("nextitem", i < n - 1 ? filtered.get(i + 1) : Value.undefined("nextitem"));
                loopScope.set("loop", loop);
                updates.get(i).accept(loopScope);
                try {
                    for (Node node : body) result.add(node.execute(loopScope));
                } catch (ContinueSignal e) {
                    continue;
                } catch (BreakSignal e) {
                    break;
                }
                noIteration = false;
            }
            if (noIteration) for (Node node : otherwise) result.add(node.execute(ctx));
            JString text = new JString();
            gather(new Value.ArrayValue(result), text, 0);
            return Value.of(text);
        }
    }
    
    static final class Break extends Node {
        String type() { return "Break"; }
        Value run(Context ctx) { throw new BreakSignal(); }
    }
    
    static final class Continue extends Node {
        String type() { return "Continue"; }
        Value run(Context ctx) { throw new ContinueSignal(); }
    }
    
    static final class Noop extends Node {
        String type() { return "Noop"; }
        Value run(Context ctx) { return Value.undefined(); }
    }
    
    static final class Comment extends Node {
        final String text;
        Comment(String text) { this.text = text; }
        String type() { return "Comment"; }
        Value run(Context ctx) { return Value.undefined(); }
    }
    
    static final class Set extends Node {
        final Node assignee, value;
        final List<Node> body;
        
        Set(Node assignee, Node value, List<Node> body) {
            this.assignee = assignee;
            this.value = value;
            this.body = body;
        }
        
        String type() { return "Set"; }
        
        Value run(Context ctx) {
            Value rhs = value != null ? value.execute(ctx) : Value.of(runAll(body, ctx));
            if (assignee instanceof Identifier id) {
                ctx.set(id.name, rhs);
            } else if (assignee instanceof TupleLiteral tuple) {
                if (!rhs.isArray()) throw new TemplateException("Cannot unpack non-iterable type in set: " + rhs.type());
                List<Value> values = rhs.asArray();
                if (values.size() != tuple.items.size()) {
                    throw new TemplateException("Too " + (tuple.items.size() > values.size() ? "few" : "many") + " items to unpack in set");
                }
                for (int i = 0; i < tuple.items.size(); i++) {
                    if (!(tuple.items.get(i) instanceof Identifier name)) {
                        throw new TemplateException("Cannot unpack to non-identifier in set: " + tuple.items.get(i).type());
                    }
                    ctx.set(name.name, values.get(i));
                }
            } else if (assignee instanceof Member member) {
                if (member.computed) throw new TemplateException("Cannot assign to computed member");
                if (!(member.property instanceof Identifier property)) throw new TemplateException("Cannot assign to member with non-identifier property");
                Value object = member.object.execute(ctx);
                if (!(object instanceof Value.ObjectValue target)) throw new TemplateException("Cannot assign to member of non-object");
                target.insert(property.name, rhs);
            } else {
                throw new TemplateException("Invalid LHS inside assignment expression: " + assignee.type());
            }
            return Value.undefined();
        }
    }
    
    static void bindParameters(String name, List<Node> parameters, Args args, Context ctx) {
        int given = args.count();
        for (int i = 0; i < parameters.size(); i++) {
            Node parameter = parameters.get(i);
            if (i < given) {
                String parameterName;
                if (parameter instanceof Identifier id) {
                    parameterName = id.name;
                } else if (parameter instanceof KeywordArgument kwarg) {
                    if (!(kwarg.key instanceof Identifier key)) throw new TemplateException("Keyword argument key must be an identifier in '" + name + "'");
                    parameterName = key.name;
                } else {
                    throw new TemplateException("Invalid parameter type in '" + name + "'");
                }
                ctx.set(parameterName, args.kwargOrPos(parameterName, i));
            } else if (parameter instanceof KeywordArgument kwarg) {
                if (!(kwarg.key instanceof Identifier key)) throw new TemplateException("Keyword argument key must be an identifier in '" + name + "'");
                ctx.set(key.name, kwarg.value.execute(args.ctx));
            } else {
                throw new TemplateException("Not enough arguments provided to '" + name + "'");
            }
        }
    }
    
    static final class Macro extends Node {
        final Node name;
        final List<Node> parameters, body;
        
        Macro(Node name, List<Node> parameters, List<Node> body) {
            this.name = name;
            this.parameters = parameters;
            this.body = body;
        }
        
        String type() { return "Macro"; }
        
        Value run(Context ctx) {
            if (!(name instanceof Identifier id)) throw new TemplateException("Macro name must be an identifier");
            String macro = id.name;
            Value.Builtin function = args -> {
                if (args.ctx.macroDepth >= Template.RECURSION_LIMIT) {
                    throw new TemplateException("macro calls are nested more than " + Template.RECURSION_LIMIT + " levels deep");
                }
                Context scope = new Context(args.ctx);
                scope.macroDepth = args.ctx.macroDepth + 1;
                bindParameters(macro, parameters, args, scope);
                return Value.of(runAll(body, scope));
            };
            ctx.set(macro, new Value.FuncValue(macro, function, null));
            return Value.undefined();
        }
    }
    
    static final class CallBlock extends Node {
        final Call call;
        final List<Node> callerParameters, body;
        
        CallBlock(Call call, List<Node> callerParameters, List<Node> body) {
            this.call = call;
            this.callerParameters = callerParameters;
            this.body = body;
        }
        
        String type() { return "CallStatement"; }
        
        Value run(Context ctx) {
            Value callee = call.callee.execute(ctx);
            if (!callee.isFunction()) throw new TemplateException("Callee is not a function: got " + callee.type());
            Context callerContext = ctx.snapshot();
            Value.Builtin caller = args -> {
                if (args.ctx.macroDepth >= Template.RECURSION_LIMIT) {
                    throw new TemplateException("macro calls are nested more than " + Template.RECURSION_LIMIT + " levels deep");
                }
                Context scope = new Context(callerContext);
                scope.macroDepth = args.ctx.macroDepth + 1;
                bindParameters("caller", callerParameters, args, scope);
                return Value.of(runAll(body, scope));
            };
            Context callContext = new Context(ctx);
            callContext.set("caller", new Value.FuncValue("caller", caller, null));
            Args args = new Args(callContext);
            callArgs(ctx, call.args, args);
            return callee.invoke(args);
        }
    }
    
    static final class FilterBlock extends Node {
        final Node filter;
        final List<Node> body;
        
        FilterBlock(Node filter, List<Node> body) {
            this.filter = filter;
            this.body = body;
        }
        
        String type() { return "FilterStatement"; }
        
        Value run(Context ctx) {
            return applyFilter(ctx, filter, Value.of(runAll(body, ctx)));
        }
    }
    
    // ---------------------------------------------------------------- expressions
    
    static final class Identifier extends Node {
        final String name;
        final Value key;
        
        Identifier(String name) {
            this.name = name;
            this.key = Value.of(name);
        }
        
        String type() { return "Identifier"; }
        
        Value run(Context ctx) {
            Value value = ctx.find(key);
            if (value != null && !value.isUndefined()) {
                if (ctx.stats) Value.markUsed(value, false, 0);
                return value;
            }
            Value.Builtin builtin = Builtins.GLOBAL.get(name);
            if (builtin != null) return new Value.FuncValue(name, builtin, null);
            return Value.undefined(name);
        }
    }
    
    static final class Literal extends Node {
        final Value value;
        final String kind;
        
        Literal(Value value, String kind) {
            this.value = value;
            this.kind = kind;
        }
        
        String type() { return kind; }
        
        Value run(Context ctx) {
            // Strings are copied, so that no render changes the tree
            return value instanceof Value.StrValue || ctx.stats ? Value.fresh(value) : value;
        }
    }
    
    static final class ArrayLiteral extends Node {
        final List<Node> items;
        ArrayLiteral(List<Node> items) { this.items = items; }
        String type() { return "ArrayLiteral"; }
        
        Value run(Context ctx) {
            List<Value> values = new ArrayList<>();
            for (Node item : items) values.add(item.execute(ctx));
            return new Value.ArrayValue(values);
        }
    }
    
    static final class TupleLiteral extends Node {
        final List<Node> items;
        TupleLiteral(List<Node> items) { this.items = items; }
        String type() { return "TupleLiteral"; }
        
        Value run(Context ctx) {
            List<Value> values = new ArrayList<>();
            for (Node item : items) values.add(item.execute(ctx));
            return new Value.TupleValue(values);
        }
    }
    
    static final class ObjectLiteral extends Node {
        final List<Node[]> pairs;
        ObjectLiteral(List<Node[]> pairs) { this.pairs = pairs; }
        String type() { return "ObjectLiteral"; }
        
        Value run(Context ctx) {
            Value.ObjectValue object = new Value.ObjectValue();
            for (Node[] pair : pairs) {
                Value key = pair[0].execute(ctx);
                object.insert(key, pair[1].execute(ctx));
            }
            return object;
        }
    }
    
    static final class Blank extends Node {
        String type() { return "BlankExpression"; }
        Value run(Context ctx) { return Value.undefined(); }
    }
    
    static final class Binary extends Node {
        final String op;
        final Node left, right;
        
        Binary(String op, Node left, Node right) {
            this.op = op;
            this.left = left;
            this.right = right;
        }
        
        String type() { return "BinaryExpression"; }
        
        Value run(Context ctx) {
            Value l = left.execute(ctx);
            if (op.equals("and")) return l.asBool() ? right.execute(ctx) : l;
            if (op.equals("or")) return l.asBool() ? l : right.execute(ctx);
            return Operators.binary(ctx, op, l, right.execute(ctx));
        }
    }
    
    static final class ComparisonChain extends Node {
        final List<Node> operands;
        final List<String> ops;
        
        ComparisonChain(List<Node> operands, List<String> ops) {
            this.operands = operands;
            this.ops = ops;
        }
        
        String type() { return "ComparisonChainExpression"; }
        
        Value run(Context ctx) {
            Value l = operands.getFirst().execute(ctx);
            Value result = null;
            for (int i = 0; i < ops.size(); i++) {
                Value r = operands.get(i + 1).execute(ctx);
                result = Operators.binary(ctx, ops.get(i), l, r);
                if (!result.asBool()) break;
                l = r;
            }
            return result;
        }
    }
    
    static final class Unary extends Node {
        final String op;
        final Node argument;
        
        Unary(String op, Node argument) {
            this.op = op;
            this.argument = argument;
        }
        
        String type() { return "UnaryExpression"; }
        
        Value run(Context ctx) {
            Value v = argument.execute(ctx);
            switch (op) {
                case "not" -> {
                    return Value.of(!v.asBool());
                }
                case "-" -> {
                    if (v.isInt()) return Value.of(-v.asInt());
                    if (v.isFloat()) return Value.of(-v.asFloat());
                    throw new TemplateException("Unary - operator requires numeric operand");
                }
                case "+" -> {
                    if (v.isNumber()) return v;
                    throw new TemplateException("Unary + operator requires numeric operand");
                }
                default -> throw new TemplateException("Unknown unary operator '" + op + "'");
            }
        }
    }
    
    static final class Ternary extends Node {
        final Node condition, whenTrue, whenFalse;
        
        Ternary(Node condition, Node whenTrue, Node whenFalse) {
            this.condition = condition;
            this.whenTrue = whenTrue;
            this.whenFalse = whenFalse;
        }
        
        String type() { return "Ternary"; }
        
        Value run(Context ctx) {
            return condition.execute(ctx).asBool() ? whenTrue.execute(ctx) : whenFalse.execute(ctx);
        }
    }
    
    /** {@code a if b} without else, and the test of a for loop */
    static final class Select extends Node {
        final Node lhs, test;
        
        Select(Node lhs, Node test) {
            this.lhs = lhs;
            this.test = test;
        }
        
        String type() { return "SelectExpression"; }
        
        Value run(Context ctx) {
            if (!test.run(ctx).asBool()) return Value.undefined();
            return lhs.run(ctx);
        }
    }
    
    static final class Test extends Node {
        final Node operand, test;
        final boolean negate;
        
        Test(Node operand, boolean negate, Node test) {
            this.operand = operand;
            this.negate = negate;
            this.test = test;
        }
        
        String type() { return "TestExpression"; }
        
        Value run(Context ctx) {
            Value input = operand.execute(ctx);
            Args args = new Args(ctx).add(input);
            String name;
            if (test instanceof Identifier id) {
                name = id.name;
            } else if (test instanceof Call call) {
                if (!(call.callee instanceof Identifier id)) throw new TemplateException("Test callee must be an identifier");
                name = id.name;
                callArgs(ctx, call.args, args);
            } else {
                throw new TemplateException("Invalid test expression");
            }
            Value.Builtin function = Builtins.GLOBAL.get("test_is_" + name);
            if (function == null) throw new TemplateException("Unknown test '" + name + "'");
            args.name = "test_is_" + name;
            if (ctx.stats) {
                Value.markUsed(input, false, 0);
                input.op(args.name);
            }
            Value result = function.apply(args);
            return negate ? Value.of(!result.asBool()) : result;
        }
    }
    
    static final class Filter extends Node {
        final Node operand, filter;
        
        Filter(Node operand, Node filter) {
            this.operand = operand;
            this.filter = filter;
        }
        
        String type() { return "FilterExpression"; }
        
        Value run(Context ctx) {
            return applyFilter(ctx, filter, operand.execute(ctx));
        }
    }
    
    static Value applyFilter(Context ctx, Node filter, Value input) {
        if (filter instanceof Identifier id) return Builtins.applyFilter(ctx, id.name, input, new Args(ctx));
        if (filter instanceof Call call) {
            if (!(call.callee instanceof Identifier id)) throw new TemplateException("Filter callee must be an identifier");
            Args args = new Args(ctx);
            callArgs(ctx, call.args, args);
            return Builtins.applyFilter(ctx, id.name, input, args);
        }
        throw new TemplateException("Invalid filter expression");
    }
    
    static final class Slice extends Node {
        final Node start, stop, step;
        
        Slice(Node start, Node stop, Node step) {
            this.start = start;
            this.stop = stop;
            this.step = step;
        }
        
        String type() { return "SliceExpression"; }
        
        Value run(Context ctx) {
            throw new TemplateException("must be handled by MemberExpression");
        }
    }
    
    static final class KeywordArgument extends Node {
        final Node key, value;
        
        KeywordArgument(Node key, Node value) {
            this.key = key;
            this.value = value;
        }
        
        String type() { return "KeywordArgumentExpression"; }
        
        Value run(Context ctx) {
            if (!(key instanceof Identifier id)) throw new TemplateException("Keyword argument key must be identifiers");
            return new Value.KwargValue(id.name, value.execute(ctx));
        }
    }
    
    static final class Spread extends Node {
        final Node argument;
        final boolean kwargs;
        
        Spread(Node argument, boolean kwargs) {
            this.argument = argument;
            this.kwargs = kwargs;
        }
        
        String type() { return "SpreadExpression"; }
    }
    
    static void callArgs(Context ctx, List<Node> nodes, Args args) {
        for (Node node : nodes) {
            if (!(node instanceof Spread spread)) {
                args.add(node.execute(ctx));
                continue;
            }
            Value value = spread.argument.execute(ctx);
            if (spread.kwargs) {
                if (!value.isObject()) throw new TemplateException("Argument after ** must be an object, got " + value.type());
                for (Map.Entry<Value.Key, Value> e : value.asObject().entrySet()) {
                    if (!e.getKey().value.isString()) throw new TemplateException("Keyword argument key must be a string, got " + e.getKey().value.type());
                    args.add(new Value.KwargValue(e.getKey().value.asString().str(), e.getValue()));
                }
            } else {
                if (!value.isArray()) throw new TemplateException("Argument after * must be an array, got " + value.type());
                for (Value item : value.asArray()) args.add(item);
            }
        }
    }
    
    static final class Call extends Node {
        final Node callee;
        final List<Node> args;
        
        Call(Node callee, List<Node> args) {
            this.callee = callee;
            this.args = args;
        }
        
        String type() { return "CallExpression"; }
        
        Value run(Context ctx) {
            Args values = new Args(ctx);
            callArgs(ctx, args, values);
            Value function = callee.execute(ctx);
            if (!function.isFunction()) throw new TemplateException("Callee is not a function: got " + function.type());
            return function.invoke(values);
        }
    }
    
    static final class Member extends Node {
        final Node object, property;
        final boolean computed;
        
        Member(Node object, Node property, boolean computed) {
            this.object = object;
            this.property = property;
            this.computed = computed;
        }
        
        String type() { return "MemberExpression"; }
        
        Value run(Context ctx) {
            Value target = object.execute(ctx);
            Value key;
            if (computed) {
                if (property instanceof Slice s) {
                    long size = target.isArray() ? target.asArray().size() : target.isString() ? target.asString().length() : 0;
                    Value step = s.step != null ? s.step.execute(ctx) : Value.of(1);
                    Value start = s.start != null ? s.start.execute(ctx) : Value.of(step.asInt() < 0 ? size - 1 : 0);
                    Value stop = s.stop != null ? s.stop.execute(ctx) : Value.of(step.asInt() < 0 ? -1 : size);
                    Value slice = Builtins.method(ctx, "slice", target, false);
                    return slice.invoke(new Args(ctx).add(start).add(stop).add(step));
                }
                key = property.execute(ctx);
            } else if (property instanceof Literal literal && literal.value.isInt()) {
                key = literal.value;
                if (key.asInt() < 0) throw new TemplateException("Static member property cannot be negative");
            } else {
                if (!(property instanceof Identifier id)) throw new TemplateException("Static member property must be an identifier");
                key = ctx.stats ? Value.fresh(id.key) : id.key;
                Value builtin = Builtins.findMethod(ctx, id.name, target);
                if (builtin != null) return builtin;
            }
            
            if (key.isUndefined()) return Value.undefined("object_property");
            if (!key.isHashable()) throw new TemplateException("Type: " + key.type() + " is not allowed as object key");
            Value found = null;
            if (target.isUndefined()) {
                return Value.undefined("object_property");
            } else if (target instanceof Value.ObjectValue o) {
                found = o.find(key);
                if (found == null || found.isUndefined()) found = Builtins.method(ctx, key.asString().str(), target, true);
            } else if (target.isArray() || target.isString()) {
                if (key.isInt() || key.isBool()) {
                    long index = key.asInt();
                    if (target.isArray()) {
                        List<Value> items = target.asArray();
                        if (index < 0) index += items.size();
                        if (index >= 0 && index < items.size()) found = items.get((int) index);
                    } else {
                        String text = target.asString().str();
                        if (index < 0) index += text.length();
                        if (index >= 0 && index < text.length()) found = Value.of(String.valueOf(text.charAt((int) index)));
                    }
                } else if (key.isString()) {
                    found = Builtins.method(ctx, key.asString().str(), target, true);
                }
            } else {
                if (!key.isString()) throw new TemplateException("Cannot access property with non-string: got " + key.type());
                found = Builtins.method(ctx, key.asString().str(), target, true);
            }
            if (found == null) found = Value.undefined("object_property");
            if (ctx.stats) {
                Value.markUsed(found, false, 0);
                Value.markUsed(target, false, 0);
                Value.markUsed(key, false, 0);
                if (target.isObject() || key.isString() || key.isFloat() || key.isArray() || key.isNone()) target.op("object_access");
                else if (key.isInt() || key.isBool()) target.op("array_access");
            }
            return found;
        }
    }
}
