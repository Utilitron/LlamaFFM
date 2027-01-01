package ffm.llama.grammar;

import ffm.llama.json.Json;

import java.util.*;

/**
 * A JSON schema, reduced to the parts that {@link JsonSchemaGrammar} can turn into a grammar. A port of llama.cpp's
 * {@code common/json-schema.cpp}.
 */
final class JsonSchema {
    
    static final int RECURSIVE_LIMIT = 128;
    
    enum Kind { ANY, REF, ANY_OF, ALL_OF, CONST, ENUM, NULL, BOOLEAN, NUMBER, INTEGER, STRING, ARRAY, TUPLE, OBJECT }
    
    enum Format { NONE, UUID, DATE, TIME, DATE_TIME }
    
    /** One part of a schema. Only the fields of its kind are used */
    static final class Node {
        final Kind kind;
        // REF
        String ref;
        Node target;
        // ANY_OF, ALL_OF, TUPLE
        final List<Node> children = new ArrayList<>();
        // CONST
        Object value;
        // ENUM
        final List<Object> values = new ArrayList<>();
        // INTEGER, bounds included
        long minimum = Long.MIN_VALUE;
        long maximum = Long.MAX_VALUE;
        // STRING
        String pattern = "";
        Format format = Format.NONE;
        int minLength = 0;
        int maxLength = -1;
        // ARRAY
        Node items;
        int minItems = 0;
        int maxItems = -1;
        // OBJECT
        final List<Property> properties = new ArrayList<>();
        Node additionalProperties;
        
        Node(Kind kind) {
            this.kind = kind;
        }
    }
    
    record Property(String name, Node schema, boolean required) {}
    
    final Node root;
    
    private final Object json;
    private final Map<String, Node> refs = new HashMap<>();
    private final Set<String> reserved = new HashSet<>();
    private final List<Node> pending = new ArrayList<>();
    private int depth;
    
    private JsonSchema(Object json) {
        this.json = json;
        this.root = node(json, "#");
        for (Node ref : pending) ref.target = refs.get(ref.ref);
    }
    
    /**
     * @throws IllegalArgumentException if the schema uses something that the grammar cannot express
     */
    static JsonSchema of(Object json) {
        return new JsonSchema(json);
    }
    
    private static IllegalArgumentException fail(String path, String message) {
        return new IllegalArgumentException("JSON schema error at " + path + ": " + message);
    }
    
    @SuppressWarnings("unchecked")
    static Map<String, Object> asObject(Object value) {
        return (Map<String, Object>) value;
    }
    
    static boolean isInteger(Object value) {
        return value instanceof Long;
    }
    
    private static int count(Map<String, Object> schema, String key, String path, int fallback) {
        if (!schema.containsKey(key)) return fallback;
        Object value = schema.get(key);
        if (!(value instanceof Long number) || number < 0 || number > Integer.MAX_VALUE) {
            throw fail(path, key + " must be a non-negative integer");
        }
        return number.intValue();
    }
    
    private static long bound(Map<String, Object> schema, String key, String path, boolean roundUp) {
        Object value = schema.get(key);
        if (value instanceof Long number) return number;
        if (!(value instanceof Double number)) throw fail(path, key + " must be a number");
        return (long) (roundUp ? Math.ceil(number) : Math.floor(number));
    }
    
    private static Format format(Map<String, Object> schema, String path) {
        if (!schema.containsKey("format")) return Format.NONE;
        if (!(schema.get("format") instanceof String format)) throw fail(path, "format must be a string");
        return switch (format) {
            case "date" -> Format.DATE;
            case "time" -> Format.TIME;
            case "date-time" -> Format.DATE_TIME;
            default -> format.equals("uuid") || (format.length() == 5 && format.startsWith("uuid") && format.charAt(4) >= '1' && format.charAt(4) <= '5')
                    ? Format.UUID : Format.NONE;
        };
    }
    
    private Object resolve(String ref, String path) {
        Object target = json;
        String[] tokens = ref.substring(1).split("/", -1);
        for (int i = 1; i < tokens.length; i++) {
            String selector = tokens[i];
            if (target instanceof Map<?, ?> map && map.containsKey(selector)) {
                target = map.get(selector);
            } else if (target instanceof List<?> list) {
                int index;
                try {
                    index = Integer.parseInt(selector);
                } catch (NumberFormatException e) {
                    index = list.size();
                }
                if (index < 0 || index >= list.size()) throw fail(path, "cannot resolve $ref " + ref + ", " + selector + " is out of range");
                target = list.get(index);
            } else {
                throw fail(path, "cannot resolve $ref " + ref + ", " + selector + " not found");
            }
        }
        return target;
    }
    
    private Node ref(Object value, String path) {
        if (!(value instanceof String ref)) throw fail(path, "$ref must be a string");
        if (!ref.startsWith("#/")) throw fail(path, "unsupported $ref " + ref + ", only references into the same document are supported");
        if (!reserved.contains(ref)) {
            // Reserve it first, so that a cycle back to this $ref stops here
            reserved.add(ref);
            refs.put(ref, node(resolve(ref, path), ref));
        }
        Node node = new Node(Kind.REF);
        node.ref = ref;
        pending.add(node);
        return node;
    }
    
    private Node alternatives(Kind kind, Object alternatives, String path) {
        if (!(alternatives instanceof List<?> list)) throw fail(path, "must be an array of schemas");
        if (list.isEmpty()) throw fail(path, "must not be empty");
        Node node = new Node(kind);
        for (int i = 0; i < list.size(); i++) node.children.add(node(list.get(i), path + "/" + i));
        return node;
    }
    
    private Node object(Map<String, Object> schema, String path) {
        Node node = new Node(Kind.OBJECT);
        Set<String> required = new HashSet<>();
        if (schema.get("required") instanceof List<?> names) {
            for (Object name : names) {
                if (name instanceof String text) required.add(text);
            }
        }
        if (schema.containsKey("properties")) {
            if (!(schema.get("properties") instanceof Map<?, ?> properties)) throw fail(path, "properties must be an object");
            for (Map.Entry<String, Object> property : asObject(properties).entrySet()) {
                String name = property.getKey();
                node.properties.add(new Property(name, node(property.getValue(), path + "/properties/" + name), required.contains(name)));
            }
        }
        if (schema.containsKey("additionalProperties")) {
            Object additional = schema.get("additionalProperties");
            if (additional instanceof Boolean allowed) {
                if (allowed) node.additionalProperties = new Node(Kind.ANY);
            } else if (additional instanceof Map) {
                node.additionalProperties = node(additional, path + "/additionalProperties");
            } else {
                throw fail(path, "additionalProperties must be a boolean or a schema");
            }
        } else if (!schema.containsKey("properties")) {
            // {"type": "object"} on its own accepts any object
            node.additionalProperties = new Node(Kind.ANY);
        }
        return node;
    }
    
    private Node array(Map<String, Object> schema, String path) {
        Node node = new Node(Kind.ARRAY);
        if (schema.containsKey("items") || schema.containsKey("prefixItems")) {
            String key = schema.containsKey("items") ? "items" : "prefixItems";
            Object items = schema.get(key);
            if (items instanceof List<?> list) {
                Node tuple = new Node(Kind.TUPLE);
                for (int i = 0; i < list.size(); i++) tuple.children.add(node(list.get(i), path + "/" + key + "/" + i));
                return tuple;
            }
            node.items = node(items, path + "/" + key);
        } else {
            node.items = new Node(Kind.ANY);
        }
        node.minItems = count(schema, "minItems", path, 0);
        node.maxItems = count(schema, "maxItems", path, -1);
        return node;
    }
    
    private Node string(Map<String, Object> schema, String path) {
        Node node = new Node(Kind.STRING);
        if (schema.containsKey("pattern")) {
            if (!(schema.get("pattern") instanceof String pattern)) throw fail(path, "pattern must be a string");
            node.pattern = pattern;
        }
        node.format = format(schema, path);
        node.minLength = count(schema, "minLength", path, 0);
        node.maxLength = count(schema, "maxLength", path, -1);
        return node;
    }
    
    private Node integer(Map<String, Object> schema, String path) {
        Node node = new Node(Kind.INTEGER);
        if (schema.containsKey("minimum")) {
            node.minimum = bound(schema, "minimum", path, true);
        } else if (schema.containsKey("exclusiveMinimum")) {
            node.minimum = bound(schema, "exclusiveMinimum", path, false) + 1;
        }
        if (schema.containsKey("maximum")) {
            node.maximum = bound(schema, "maximum", path, false);
        } else if (schema.containsKey("exclusiveMaximum")) {
            node.maximum = bound(schema, "exclusiveMaximum", path, true) - 1;
        }
        return node;
    }
    
    private Node node(Object schema, String path) {
        if (++depth > RECURSIVE_LIMIT) throw new IllegalArgumentException("JSON schema is nested more than " + RECURSIVE_LIMIT + " levels deep");
        try {
            return build(schema, path);
        } finally {
            depth--;
        }
    }
    
    private Node build(Object json, String path) {
        if (json instanceof Boolean matches) {
            // true matches any value, like {}. false matches nothing, which a grammar cannot express
            if (matches) return new Node(Kind.ANY);
            throw fail(path, "false schema is not supported");
        }
        if (!(json instanceof Map<?, ?> map)) throw fail(path, "schema must be an object");
        Map<String, Object> schema = asObject(map);
        if (schema.containsKey("$ref")) return ref(schema.get("$ref"), path);
        if ((schema.containsKey("oneOf") || schema.containsKey("anyOf")) && !schema.containsKey("properties")) {
            String key = schema.containsKey("oneOf") ? "oneOf" : "anyOf";
            return alternatives(Kind.ANY_OF, schema.get(key), path + "/" + key);
        }
        Object type = schema.getOrDefault("type", Json.NULL);
        if (type instanceof List<?> types) {
            // {"type": ["a", "b"], ...} is {"anyOf": [{"type": "a", ...}, {"type": "b", ...}]}
            if (types.isEmpty()) throw fail(path, "type must not be empty");
            Node node = new Node(Kind.ANY_OF);
            for (int i = 0; i < types.size(); i++) {
                Map<String, Object> alternative = new LinkedHashMap<>(schema);
                alternative.put("type", types.get(i));
                node.children.add(node(alternative, path + "/type/" + i));
            }
            return node;
        }
        if (schema.containsKey("const")) {
            Node node = new Node(Kind.CONST);
            node.value = schema.get("const");
            return node;
        }
        if (schema.containsKey("enum")) {
            if (!(schema.get("enum") instanceof List<?> values) || values.isEmpty()) throw fail(path, "enum must be a non-empty array");
            Node node = new Node(Kind.ENUM);
            node.values.addAll(values);
            return node;
        }
        if (type != Json.NULL && !(type instanceof String)) throw fail(path, "type must be a string or an array of strings");
        String typeName = type instanceof String text ? text : "";
        boolean hasProperties = schema.containsKey("properties")
                || (schema.containsKey("additionalProperties") && !Boolean.TRUE.equals(schema.get("additionalProperties")));
        if (typeName.isEmpty()) {
            // Without a type the structural keywords decide, in the same order as the converter
            if (hasProperties) return object(schema, path);
            if (schema.containsKey("allOf")) return alternatives(Kind.ALL_OF, schema.get("allOf"), path + "/allOf");
            if (schema.containsKey("items") || schema.containsKey("prefixItems")) return array(schema, path);
            if (schema.containsKey("pattern") || schema.containsKey("minLength") || schema.containsKey("maxLength")
                    || format(schema, path) != Format.NONE) {
                return string(schema, path);
            }
            return new Node(Kind.ANY);
        }
        return switch (typeName) {
            case "object" -> !hasProperties && schema.containsKey("allOf")
                    ? alternatives(Kind.ALL_OF, schema.get("allOf"), path + "/allOf") : object(schema, path);
            case "string" -> schema.containsKey("allOf")
                    ? alternatives(Kind.ALL_OF, schema.get("allOf"), path + "/allOf") : string(schema, path);
            case "array" -> array(schema, path);
            case "integer" -> integer(schema, path);
            case "number" -> new Node(Kind.NUMBER);
            case "boolean" -> new Node(Kind.BOOLEAN);
            case "null" -> new Node(Kind.NULL);
            default -> throw fail(path, "unrecognized type " + typeName);
        };
    }
}
