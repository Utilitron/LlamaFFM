package ffm.llama.chat.peg;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

/** The nodes a parse made. A port of llama.cpp's {@code common_peg_ast_arena} */
public final class AstArena {
    
    public static final int INVALID = -1;
    
    private final List<AstNode> nodes = new ArrayList<>();
    
    int add(String rule, String tag, int start, int end, String text, List<Integer> children, boolean partial,
            List<ParseResult.InvalidUtf8> invalidUtf8) {
        int id = nodes.size();
        nodes.add(new AstNode(id, rule, tag, start, end, text, List.copyOf(children), partial, List.copyOf(invalidUtf8)));
        return id;
    }
    
    public AstNode get(int id) {
        return nodes.get(id);
    }
    
    public int size() {
        return nodes.size();
    }
    
    public int findByTag(AstNode parent, String tag) {
        return findByTag(parent, tag, 3);
    }
    
    public int findByTag(AstNode parent, String tag, int maxDepth) {
        for (int childId : parent.children()) {
            AstNode child = get(childId);
            if (child.tag().equals(tag)) return childId;
            if (maxDepth > 1) {
                int result = findByTag(child, tag, maxDepth - 1);
                if (result != INVALID) return result;
            }
        }
        return INVALID;
    }
    
    public int findByRule(AstNode parent, String rule) {
        return findByRule(parent, rule, 3);
    }
    
    public int findByRule(AstNode parent, String rule, int maxDepth) {
        for (int childId : parent.children()) {
            AstNode child = get(childId);
            if (child.rule().equals(rule)) return childId;
            if (maxDepth > 1) {
                int result = findByRule(child, rule, maxDepth - 1);
                if (result != INVALID) return result;
            }
        }
        return INVALID;
    }
    
    /** Visit the node and its descendants, parents first, without recursion */
    public void visit(int id, Consumer<AstNode> visitor) {
        ArrayList<Integer> stack = new ArrayList<>();
        stack.add(id);
        while (!stack.isEmpty()) {
            int current = stack.remove(stack.size() - 1);
            if (current == INVALID) continue;
            AstNode node = get(current);
            visitor.accept(node);
            List<Integer> children = node.children();
            for (int i = children.size() - 1; i >= 0; i--) stack.add(children.get(i));
        }
    }
    
    public void visit(ParseResult result, Consumer<AstNode> visitor) {
        for (int node : result.nodes()) visit(node, visitor);
    }
    
    /** The tree as text, for debugging */
    public String dump() {
        StringBuilder out = new StringBuilder();
        for (AstNode node : nodes) dump(node, out, 0);
        return out.toString();
    }
    
    private void dump(AstNode node, StringBuilder out, int indent) {
        out.append("  ".repeat(indent)).append("NODE ").append(node.id());
        if (!node.rule().isEmpty()) out.append(" (rule ").append(node.rule()).append(')');
        if (!node.tag().isEmpty()) out.append(" (tag ").append(node.tag()).append(')');
        out.append(" ['").append(node.text()).append("']\n");
        for (int child : node.children()) dump(get(child), out, indent + 1);
    }
}
