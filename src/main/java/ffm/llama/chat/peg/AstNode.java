package ffm.llama.chat.peg;

import java.util.List;

/**
 * A node of the tree that a parse makes, for a rule or a tag
 *
 * @param rule     The rule's name, or empty for a tag
 * @param tag      The tag, or empty for a rule
 * @param start    The first input byte
 * @param end      The byte after the last
 * @param partial  Whether the input ended before the node was complete
 */
public record AstNode(int id, String rule, String tag, int start, int end, String text, List<Integer> children,
                      boolean partial, List<ParseResult.InvalidUtf8> invalidUtf8) {}
