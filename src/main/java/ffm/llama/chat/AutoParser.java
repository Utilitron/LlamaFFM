package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegBuilder;
import ffm.llama.chat.peg.ParseContext;
import ffm.llama.chat.peg.ParseResult;
import ffm.llama.chat.peg.Parser;
import ffm.llama.chat.peg.PegArena;
import ffm.llama.chat.peg.PegBuilder;
import ffm.llama.chat.peg.PegTokens;
import ffm.llama.grammar.JsonSchema;
import ffm.llama.jinja.TemplateCaps;
import ffm.llama.json.Json;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Function;

/**
 * What a chat template does with reasoning, content and tool calls, found by rendering it with test messages and
 * comparing the outputs. A port of llama.cpp's differential analyzer (common/chat-diff-analyzer.cpp and
 * chat-auto-parser-helpers.cpp), with the same test messages and the same fixes for known templates.
 * <p>
 * llama.cpp compares the rendered text byte by byte, and this class character by character, which only differs where
 * two different characters outside ASCII start with the same bytes.
 */
final class AutoParser {

    enum ReasoningMode { NONE, TAG_BASED, TOOLS_ONLY }

    enum ContentMode { PLAIN, ALWAYS_WRAPPED, WRAPPED_WITH_REASONING }

    enum CallIdPosition { NONE, PRE_FUNC_NAME, BETWEEN_FUNC_AND_ARGS, POST_ARGS }

    enum ToolFormat { NONE, JSON_NATIVE, TAG_WITH_JSON, TAG_WITH_TAGGED }

    /** Renders the template, as llama.cpp's common_chat_template_direct_apply does */
    interface Renderer {
        /** @return the rendered template, or null if the template fails */
        String render(List<Object> messages, List<Object> tools, boolean addGenerationPrompt, boolean enableThinking);
    }

    static final String FUN_FIRST = "FFF_FIRST_FUN_F";
    static final String FUN_SECOND = "SSS_SECOND_FUN_S";
    static final String ARG_FIRST = "AA_ARG_FST_AA";
    static final String ARG_SECOND = "BB_ARG_SND_BB";
    static final String USER_MSG = "U_USER_MSG Hello END_U";
    static final String USER_MSG_TWO = "V_USER_MSG Hello END_V";
    static final String ASSISTANT_MSG = "A_ASST_MSG I can help END_A";
    static final String THINKING_CONTENT = "REASON_PART I am thinking END_R";
    static final String CALL_ID_001 = "call00001";
    static final String CALL_ID_002 = "call00002";
    static final String CALL_ID_999 = "call99999";

    TemplateCaps caps;
    String userStart = "";
    String assistantStart = "";

    // reasoning
    ReasoningMode reasoningMode = ReasoningMode.NONE;
    String reasoningStart = "";
    String reasoningEnd = "";

    // content
    ContentMode contentMode = ContentMode.PLAIN;
    String contentStart = "";
    String contentEnd = "";

    // tool call format
    ToolFormat toolMode = ToolFormat.NONE;
    String sectionStart = "";
    String sectionEnd = "";
    String perCallStart = "";
    String perCallEnd = "";
    boolean funNameIsKey;
    boolean toolsArrayWrapped;
    boolean openaiWrapperTrigger;
    String functionField = "function";
    String nameField = "name";
    String argsField = "arguments";
    String idField = "";
    String genIdField = "";
    final List<String> parameterOrder = new ArrayList<>();

    // function
    String namePrefix = "";
    String nameSuffix = "";
    String argsSeparator = "";
    String functionClose = "";

    // arguments
    String argsStart = "";
    String argsEnd = "";
    String argNamePrefix = "";
    String argNameSuffix = "";
    String argValuePrefix = "";
    String argValueSuffix = "";
    String argSeparator = "";
    boolean tolerateIntertagWhitespace;

    // call ids
    CallIdPosition callIdPos = CallIdPosition.NONE;
    String callIdPrefix = "";
    String callIdSuffix = "";

    final List<String> preservedTokens = new ArrayList<>();
    final List<String> additionalStops = new ArrayList<>();

    private Renderer renderer;

    private AutoParser() {}

    /**
     * Analyze a template
     *
     * @throws RuntimeException where llama.cpp's analysis fails
     */
    static AutoParser analyze(String source, TemplateCaps caps, Renderer renderer) {
        AutoParser a = new AutoParser();
        a.caps = caps;
        a.renderer = renderer;
        a.analyzeReasoning(caps.supportsToolCalls());
        a.analyzeContent();
        if (caps.supportsToolCalls()) a.analyzeTools(caps.supportsParallelToolCalls());
        a.assistantStart = a.detectAssistantStartMarker();
        a.userStart = a.detectUserStartMarker();
        a.collectPreservedTokens();
        a.applyWorkarounds(source);
        a.renderer = null;
        return a;
    }

    boolean contentAlwaysWrapped() {
        return contentMode == ContentMode.ALWAYS_WRAPPED && !contentStart.isEmpty() && !contentEnd.isEmpty();
    }

    // ---- test messages ----

    private static Map<String, Object> obj(Object... keysAndValues) {
        Map<String, Object> out = new LinkedHashMap<>();
        for (int i = 0; i < keysAndValues.length; i += 2) out.put((String) keysAndValues[i], keysAndValues[i + 1]);
        return out;
    }

    private static List<Object> list(Object... items) {
        return new ArrayList<>(List.of(items));
    }

    private static Map<String, Object> paramsSchema() {
        return obj("type", "object",
                "properties", obj(ARG_FIRST, obj("type", "string", "description", "First argument"),
                        ARG_SECOND, obj("type", "string", "description", "Second argument")),
                "required", list());
    }

    private static List<Object> tools() {
        return list(obj("type", "function", "function", obj("name", FUN_FIRST, "description", "Test function foo", "parameters", paramsSchema())),
                obj("type", "function", "function", obj("name", FUN_SECOND, "description", "Test function bar", "parameters", paramsSchema())));
    }

    private static Map<String, Object> user() {
        return obj("role", "user", "content", USER_MSG);
    }

    private static Map<String, Object> assistant(Object content) {
        return obj("role", "assistant", "content", content);
    }

    private static Map<String, Object> assistantWithCalls(Object content, Object... calls) {
        return obj("role", "assistant", "content", content, "tool_calls", list(calls));
    }

    private Map<String, Object> toolCall(String name, Map<String, Object> args, String id) {
        Object arguments = caps.supportsObjectArguments() ? args : Json.write(args);
        return obj("id", id, "type", "function", "function", obj("name", name, "arguments", arguments));
    }

    private Map<String, Object> firstToolCallZeroArgs() {
        return toolCall(FUN_FIRST, obj(), CALL_ID_001);
    }

    private Map<String, Object> firstToolCallOneArg() {
        return toolCall(FUN_FIRST, obj(ARG_FIRST, "XXXX"), CALL_ID_001);
    }

    private Map<String, Object> firstToolCallOneArgOtherVal() {
        return toolCall(FUN_FIRST, obj(ARG_FIRST, "YYYY"), CALL_ID_001);
    }

    private Map<String, Object> firstToolCallOtherArg() {
        return toolCall(FUN_FIRST, obj(ARG_SECOND, "YYYY"), CALL_ID_001);
    }

    private Map<String, Object> firstToolCall() {
        return toolCall(FUN_FIRST, obj(ARG_FIRST, "XXXX", ARG_SECOND, "YYYY"), CALL_ID_001);
    }

    private Map<String, Object> secondToolCall() {
        return toolCall(FUN_SECOND, obj(ARG_FIRST, "XXXX", ARG_SECOND, "YYYY"), CALL_ID_002);
    }

    private Map<String, Object> firstToolCallAltId() {
        return toolCall(FUN_FIRST, obj(ARG_FIRST, "XXXX", ARG_SECOND, "YYYY"), CALL_ID_999);
    }

    // ---- rendering and comparing ----

    private record Params(List<Object> messages, List<Object> tools, boolean addGenerationPrompt, boolean enableThinking) {
        Params messages(Object... m) {
            return new Params(list(m), tools, addGenerationPrompt, enableThinking);
        }
    }

    private static Params params(List<Object> messages, boolean withTools, boolean addGenerationPrompt, boolean enableThinking) {
        return new Params(messages, withTools ? tools() : null, addGenerationPrompt, enableThinking);
    }

    record Diff(String prefix, String suffix, String left, String right) {}

    private record Comparison(Diff diff, String outputA, String outputB) {}

    private String render(Params p) {
        return renderer.render(p.messages, p.tools, p.addGenerationPrompt, p.enableThinking);
    }

    private Comparison compare(Params a, Params b) {
        String outputA = render(a);
        String outputB = render(b);
        if (outputA == null || outputB == null) return null;
        return new Comparison(diffSplit(outputA, outputB), outputA, outputB);
    }

    // ---- string helpers, as in chat-auto-parser-helpers.cpp ----

    /** C's isspace in the C locale */
    static boolean isSpace(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == 0x0B || c == '\f' || c == '\r';
    }

    static String trim(String s) {
        int start = 0;
        while (start < s.length() && isSpace(s.charAt(start))) start++;
        if (start == s.length()) return "";
        int end = s.length() - 1;
        while (end > start && isSpace(s.charAt(end))) end--;
        return s.substring(start, end + 1);
    }

    static String trimLeading(String s) {
        int start = 0;
        while (start < s.length() && isSpace(s.charAt(start))) start++;
        return s.substring(start);
    }

    private static int commonPrefixLength(String a, String b) {
        int n = 0;
        int min = Math.min(a.length(), b.length());
        while (n < min && a.charAt(n) == b.charAt(n)) n++;
        return n;
    }

    private static int commonSuffixLength(String a, String b) {
        int n = 0;
        int min = Math.min(a.length(), b.length());
        while (n < min && a.charAt(a.length() - 1 - n) == b.charAt(b.length() - 1 - n)) n++;
        return n;
    }

    /** std::string::substr: a position past the end throws, a length past the end or below zero takes the rest */
    private static String substr(String s, int pos, int length) {
        if (pos < 0 || pos > s.length()) throw new StringIndexOutOfBoundsException("substr position " + pos + " in a string of " + s.length());
        if (length < 0 || pos + (long) length > s.length()) return s.substring(pos);
        return s.substring(pos, pos + length);
    }

    /** std::string::substr with a position that may be npos plus something, which wraps around */
    private static String substrFrom(String s, int pos) {
        return substr(s, pos, -1);
    }

    enum SegmentType { TEXT, MARKER }

    record Segment(SegmentType type, String value) {}

    /** Split text into markers such as {@code <tag>} or {@code [TAG]} and the text between them */
    static List<Segment> segmentize(String text) {
        List<Segment> out = new ArrayList<>();
        boolean inMarker = false;
        char opener = 0;
        int lastBorder = 0;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (!inMarker && (c == '<' || c == '[')) {
                if (lastBorder < i) out.add(new Segment(SegmentType.TEXT, text.substring(lastBorder, i)));
                lastBorder = i;
                inMarker = true;
                opener = c;
            } else if (inMarker && ((opener == '<' && c == '>') || (opener == '[' && c == ']'))) {
                out.add(new Segment(SegmentType.MARKER, text.substring(lastBorder, i + 1)));
                lastBorder = i + 1;
                inMarker = false;
                opener = 0;
            }
        }
        if (lastBorder < text.length()) out.add(new Segment(SegmentType.TEXT, text.substring(lastBorder)));
        return out;
    }

    static List<Segment> pruneWhitespace(List<Segment> segments) {
        List<Segment> out = new ArrayList<>();
        for (Segment s : segments) if (!trim(s.value).isEmpty()) out.add(s);
        return out;
    }

    /** The common start and end of two renders, by markers and then by characters, and what differs between them */
    static Diff diffSplit(String left, String right) {
        List<Segment> ls = segmentize(left);
        List<Segment> rs = segmentize(right);
        if (ls.isEmpty()) return new Diff("", "", "", right);
        if (rs.isEmpty()) return new Diff("", "", left, "");
        int lStart = 0, lEnd = ls.size() - 1, rStart = 0, rEnd = rs.size() - 1;
        StringBuilder prefix = new StringBuilder();
        String suffix = "";
        boolean lFull = false, rFull = false;
        while (lStart != lEnd && rStart != rEnd) {
            boolean advanced = false;
            if (ls.get(lStart).equals(rs.get(rStart))) {
                prefix.append(ls.get(lStart).value);
                lStart++;
                rStart++;
                advanced = true;
            }
            if (ls.get(lEnd).equals(rs.get(rEnd))) {
                suffix = ls.get(lEnd).value + suffix;
                if (lStart != lEnd) lEnd--;
                else lFull = true;
                if (rStart != rEnd) rEnd--;
                else rFull = true;
                advanced = true;
            }
            if (!advanced) break;
        }
        if (lStart == lEnd && rStart != rEnd) {
            if (ls.get(lStart).equals(rs.get(rEnd))) {
                suffix = rs.get(rEnd).value + suffix;
                rEnd--;
                lFull = true;
            } else if (ls.get(lStart).equals(rs.get(rStart))) {
                prefix.append(rs.get(rStart).value);
                rStart++;
                lFull = true;
            }
        } else if (rStart == rEnd && lStart != lEnd) {
            if (ls.get(lEnd).equals(rs.get(rStart))) {
                suffix = ls.get(lEnd).value + suffix;
                lEnd--;
                rFull = true;
            } else if (ls.get(lStart).equals(rs.get(rStart))) {
                prefix.append(ls.get(lStart).value);
                lStart++;
                rFull = true;
            }
        } else if (lStart == lEnd && rStart == rEnd && ls.get(lStart).equals(rs.get(rStart)) && ls.get(lStart).type == SegmentType.MARKER) {
            prefix.append(rs.get(rStart).value);
            lFull = true;
            rFull = true;
        }
        boolean textSuffix = ls.get(lEnd).type == SegmentType.TEXT && rs.get(rEnd).type == SegmentType.TEXT;
        boolean textPrefix = rs.get(rStart).type == SegmentType.TEXT && ls.get(lStart).type == SegmentType.TEXT;
        String remLeft = join(ls, lStart, lFull ? lEnd : lEnd + 1);
        String remRight = join(rs, rStart, rFull ? rEnd : rEnd + 1);
        int suffixLen = textSuffix ? commonSuffixLength(remLeft, remRight) : 0;
        int prefixLen = textPrefix ? commonPrefixLength(remLeft.substring(0, remLeft.length() - suffixLen),
                remRight.substring(0, remRight.length() - suffixLen)) : 0;
        prefix.append(remLeft, 0, prefixLen);
        suffix = remLeft.substring(remLeft.length() - suffixLen) + suffix;
        String l = remLeft.substring(prefixLen, remLeft.length() - suffixLen);
        String r = remRight.substring(prefixLen, remRight.length() - suffixLen);
        String p = prefix.toString();
        if (l.isEmpty() && r.isEmpty()) {
            p = left;
            suffix = "";
        }
        if (l.isEmpty() && !r.isEmpty() && left.length() <= right.length() && right.startsWith(left)) {
            p = left;
            suffix = "";
            r = right.substring(left.length());
        }
        return new Diff(p, suffix, l, r);
    }

    private static String join(List<Segment> segments, int from, int to) {
        StringBuilder out = new StringBuilder();
        for (int i = from; i < to; i++) out.append(segments.get(i).value);
        return out.toString();
    }

    /** The text before where left and right's common start appears in full */
    static String untilCommonPrefix(String full, String left, String right) {
        int n = commonPrefixLength(left, right);
        if (n == 0) return "";
        int pos = full.indexOf(left.substring(0, n));
        return pos < 0 ? "" : full.substring(0, pos);
    }

    /** The text after where left and right's common end last appears in full */
    static String afterCommonSuffix(String full, String left, String right) {
        int n = commonSuffixLength(left, right);
        if (n == 0) return "";
        int pos = full.lastIndexOf(left.substring(left.length() - n));
        return pos < 0 ? "" : full.substring(pos + n);
    }

    // ---- tagged parsers, as in chat-peg-parser.cpp ----

    private record Tagged(ParseResult result, Map<String, String> tags) {
        boolean success() {
            return result.success();
        }

        String tag(String name) {
            return tags.getOrDefault(name, "");
        }
    }

    private static PegArena tagged(Function<PegBuilder, Parser> fn) {
        PegBuilder builder = new PegBuilder();
        builder.setRoot(fn.apply(builder));
        return builder.build();
    }

    private static Tagged extract(ParseContext ctx, ParseResult result) {
        Map<String, String> tags = new HashMap<>();
        ctx.ast().visit(result, node -> {
            if (!node.tag().isEmpty()) tags.put(node.tag(), node.text());
        });
        return new Tagged(result, tags);
    }

    private static Tagged parseAndExtract(PegArena arena, String input) {
        ParseContext ctx = new ParseContext(input, 0);
        return extract(ctx, arena.parse(ctx));
    }

    /** Parse from the first position where the parser matches */
    private static Tagged parseAnywhere(PegArena arena, String input) {
        if (input.isEmpty()) return parseAndExtract(arena, input);
        int length = input.getBytes(StandardCharsets.UTF_8).length;
        for (int i = 0; i < length; i++) {
            ParseContext ctx = new ParseContext(input, 0);
            ParseResult result = arena.parse(ctx, i);
            if (result.success() || i == length - 1) return extract(ctx, result);
        }
        throw new IllegalStateException("unreachable");
    }

    private static Parser tagSpace(PegBuilder p, String tag, Parser... parts) {
        return p.tag(tag, p.sequence(parts));
    }

    // ---- analysis ----

    private void analyzeReasoning(boolean supportsTools) {
        compareReasoningPresence();
        compareThinkingEnabled();
        if (supportsTools) compareReasoningScope();
    }

    private void compareReasoningPresence() {
        Map<String, Object> withReasoning = obj("role", "assistant", "content", ASSISTANT_MSG, "reasoning_content", THINKING_CONTENT);
        Params a = params(list(user(), assistant(ASSISTANT_MSG)), false, false, true);
        Comparison c = compare(a, a.messages(user(), withReasoning));
        if (c == null) return;
        Diff diff = c.diff;
        if (!diff.right.isEmpty() && diff.right.contains(THINKING_CONTENT)) {
            PegArena delimiter = tagged(p -> p.sequence(p.literal(THINKING_CONTENT), p.space(),
                    p.optional(tagSpace(p, "post", p.marker(), p.space())), p.rest()));
            PegArena wrapped = tagged(p -> p.sequence(tagSpace(p, "pre", p.marker(), p.space()), p.literal(THINKING_CONTENT),
                    tagSpace(p, "post", p.space(), p.marker(), p.space()), p.rest()));
            Tagged result = parseAnywhere(wrapped, c.outputB);
            if (!result.success()) result = parseAnywhere(delimiter, c.outputB);
            if (result.success()) {
                if (!result.tag("pre").isEmpty() && !result.tag("post").isEmpty()) {
                    reasoningMode = ReasoningMode.TAG_BASED;
                    reasoningStart = result.tag("pre");
                    reasoningEnd = result.tag("post");
                } else if (!result.tag("post").isEmpty()) {
                    reasoningMode = ReasoningMode.TAG_BASED;
                    reasoningEnd = result.tag("post");
                }
            }
        }
    }

    private void compareThinkingEnabled() {
        Params a = params(list(user()), false, true, false);
        Comparison c = compare(a, new Params(a.messages, a.tools, true, true));
        if (c == null) return;
        Diff diff = c.diff;
        String leftTrimmed = trim(diff.left);
        String rightTrimmed = trim(diff.right);
        if (leftTrimmed.isEmpty() && !diff.right.isEmpty()) {
            if (!rightTrimmed.isEmpty() && c.outputB.endsWith(rightTrimmed)) {
                if (reasoningStart.isEmpty()) {
                    reasoningStart = diff.right;
                    reasoningMode = ReasoningMode.TAG_BASED;
                }
            }
        } else if (rightTrimmed.isEmpty() && !diff.left.isEmpty()) {
            if (!leftTrimmed.isEmpty() && c.outputA.endsWith(leftTrimmed)) {
                if (reasoningEnd.isEmpty()) {
                    List<Segment> seg = pruneWhitespace(segmentize(c.outputA));
                    if (seg.size() >= 2 && seg.getLast().value.equals(leftTrimmed) && seg.get(seg.size() - 2).type == SegmentType.MARKER) {
                        reasoningStart = seg.get(seg.size() - 2).value;
                    }
                    reasoningEnd = diff.left;
                    reasoningMode = ReasoningMode.TAG_BASED;
                }
            }
        } else if (!leftTrimmed.isEmpty() && !rightTrimmed.isEmpty()) {
            // The whole outputs differ, as when SmolLM3 changes its system message: look for where the end of one
            // output's generation prompt appears in the other, followed by reasoning markers
            for (int dir = 0; dir < 2; dir++) {
                String base = dir == 0 ? c.outputB : c.outputA;
                String extended = dir == 0 ? c.outputA : c.outputB;
                String anchor = lastBytes(base, 64);
                int pos = extended.lastIndexOf(anchor);
                if (pos < 0 || pos + anchor.length() >= extended.length()) continue;
                String extra = trim(extended.substring(pos + anchor.length()));
                if (extra.isEmpty()) continue;
                List<Segment> seg = pruneWhitespace(segmentize(extra));
                if (seg.size() == 2 && seg.get(0).type == SegmentType.MARKER && seg.get(1).type == SegmentType.MARKER) {
                    if (reasoningStart.isEmpty()) reasoningStart = seg.get(0).value;
                    if (reasoningEnd.isEmpty()) reasoningEnd = seg.get(1).value;
                    reasoningMode = ReasoningMode.TAG_BASED;
                    break;
                }
            }
        }
        if (reasoningMode == ReasoningMode.NONE && reasoningStart.isEmpty() && !reasoningEnd.isEmpty()) {
            reasoningMode = ReasoningMode.TAG_BASED;
        }
    }

    /** The end of the string that fits in the given number of UTF-8 bytes, without splitting a character */
    private static String lastBytes(String s, int bytes) {
        int start = s.length();
        int used = 0;
        while (start > 0) {
            int cp = s.codePointBefore(start);
            int n = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
            if (used + n > bytes) break;
            used += n;
            start -= Character.charCount(cp);
        }
        return s.substring(start);
    }

    private void compareReasoningScope() {
        Map<String, Object> withContent = obj("role", "assistant", "content", ASSISTANT_MSG, "reasoning_content", THINKING_CONTENT);
        Map<String, Object> withTools = obj("role", "assistant", "content", Json.NULL, "reasoning_content", THINKING_CONTENT,
                "tool_calls", list(toolCall(FUN_FIRST, obj(ARG_FIRST, "VVVV", ARG_SECOND, "XXXX"), CALL_ID_001)));
        Params a = params(list(user(), withContent), true, false, true);
        Comparison c = compare(a, a.messages(user(), withTools));
        if (c == null) return;
        boolean inA = c.outputA.contains(THINKING_CONTENT);
        boolean inB = c.outputB.contains(THINKING_CONTENT);
        if (!inA && inB) {
            reasoningMode = ReasoningMode.TOOLS_ONLY;
            PegArena wrapped = tagged(p -> p.sequence(tagSpace(p, "pre", p.marker(), p.space()), p.literal(THINKING_CONTENT), p.space(),
                    tagSpace(p, "post", p.marker(), p.space())));
            Tagged result = parseAnywhere(wrapped, c.outputB);
            if (result.success()) {
                reasoningStart = result.tag("pre");
                reasoningEnd = result.tag("post");
            } else {
                PegArena delimiter = tagged(p -> p.sequence(p.literal(THINKING_CONTENT), p.space(),
                        p.optional(tagSpace(p, "post", p.marker(), p.space()))));
                result = parseAnywhere(delimiter, c.outputB);
                if (result.success()) {
                    reasoningEnd = result.tag("post");
                } else {
                    reasoningMode = ReasoningMode.NONE;
                }
            }
        }
    }

    private void analyzeContent() {
        Map<String, Object> withTools = assistantWithCalls("", toolCall("test_func", obj("arg1", "value1"), CALL_ID_001));
        Map<String, Object> withReasoning = obj("role", "assistant", "content", "", "reasoning_content", THINKING_CONTENT);
        Params contentOnly = params(list(user(), assistant(ASSISTANT_MSG)), true, false, true);
        Comparison cTools = compare(contentOnly, contentOnly.messages(user(), withTools));
        Comparison cReasoning = compare(contentOnly, contentOnly.messages(user(), withReasoning));
        if (cTools == null || cReasoning == null) return;
        Diff diffTools = cTools.diff;
        Diff diffReasoning = cReasoning.diff;
        String response = ASSISTANT_MSG;

        boolean foundPlain = false;
        if (trim(diffTools.left).equals(response)) {
            PegArena parser = tagged(p -> p.sequence(p.space(), p.literal(diffReasoning.left), p.space(), p.optional(p.marker()), p.space(), p.end()));
            if (parseAndExtract(parser, diffReasoning.left).success()) {
                // only the content in the diff, possibly with a stray end marker
                contentMode = ContentMode.PLAIN;
                foundPlain = true;
            } else if (reasoningMode != ReasoningMode.NONE && !reasoningEnd.isEmpty()) {
                PegArena afterReasoning = tagged(p -> p.sequence(p.literal(reasoningEnd), p.space(), p.literal(response)));
                if (parseAnywhere(afterReasoning, diffReasoning.left).success()) {
                    contentMode = ContentMode.PLAIN;
                    foundPlain = true;
                }
            }
        }
        if (!foundPlain) {
            String rdiff = diffReasoning.left;
            if (!reasoningEnd.isEmpty() && rdiff.contains(reasoningEnd)) {
                rdiff = rdiff.substring(rdiff.indexOf(reasoningEnd) + reasoningEnd.length());
            }
            String pureContent = rdiff.length() > diffTools.left.length() ? rdiff : diffTools.left;
            PegArena wrapped = tagged(p -> p.sequence(tagSpace(p, "pre", p.marker(), p.space()), p.literal(response), p.space(),
                    tagSpace(p, "post", p.marker(), p.space()), p.rest()));
            Tagged result = parseAnywhere(wrapped, pureContent);
            contentStart = result.tag("pre");
            contentEnd = result.tag("post");
        }
        if (!contentStart.isEmpty() || !contentEnd.isEmpty()) contentMode = ContentMode.ALWAYS_WRAPPED;
    }

    private void analyzeTools(boolean supportsParallelToolCalls) {
        analyzeToolCalls(supportsParallelToolCalls);
        if (toolMode != ToolFormat.NONE && toolMode != ToolFormat.JSON_NATIVE) {
            if (supportsParallelToolCalls) checkPerCallMarkers();
            extractFunctionMarkers();
            if (toolMode == ToolFormat.TAG_WITH_TAGGED) {
                extractArgumentNameMarkers();
                extractArgumentValueMarkers();
            }
            extractArgumentSeparator();
            // llama.cpp's extract_args_markers only reads JSON_NATIVE templates, which never get here
            extractCallIdMarkers();
        }
    }

    private void analyzeToolCalls(boolean supportsParallelToolCalls) {
        Params a = params(list(user(), assistant(ASSISTANT_MSG)), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCall())));
        if (c == null) return;
        String toolSection = c.diff.right;
        if (toolSection.isEmpty()) return;
        analyzeToolCallFormat(toolSection, FUN_FIRST, ARG_FIRST, supportsParallelToolCalls);
    }

    private void analyzeToolCallFormat(String haystack, String funNeedle, String argNeedle, boolean supportsParallelToolCalls) {
        boolean funQuote = inJsonHaystack(haystack, funNeedle);
        boolean argQuote = inJsonHaystack(haystack, argNeedle);
        if (funQuote) {
            toolMode = ToolFormat.JSON_NATIVE;
        } else if (argQuote) {
            toolMode = ToolFormat.TAG_WITH_JSON;
        } else {
            toolMode = ToolFormat.TAG_WITH_TAGGED;
        }

        // take out the reasoning markers
        String clean = haystack;
        if (!reasoningStart.isEmpty()) {
            int pos = haystack.indexOf(reasoningStart);
            if (pos >= 0) clean = haystack.substring(0, pos) + haystack.substring(pos + reasoningStart.length());
        }
        if (!reasoningEnd.isEmpty()) {
            int pos = clean.indexOf(reasoningEnd);
            if (pos >= 0) clean = clean.substring(0, pos) + clean.substring(pos + reasoningEnd.length());
        }

        if (toolMode == ToolFormat.JSON_NATIVE) {
            analyzeJsonNative(clean, funNeedle, argNeedle);
            if (supportsParallelToolCalls) analyzeJsonNativeParallelCalls();
        } else {
            analyzeNonJson(clean, funNeedle);
        }
        // the end markers do not change the content, so their whitespace need not match
        sectionEnd = trim(sectionEnd);
        perCallEnd = trim(perCallEnd);
    }

    private static boolean inJsonHaystack(String haystack, String needle) {
        PegArena parser = tagged(p -> p.sequence(p.choice(p.literal("{"), p.literal(":")), p.space(),
                p.choice(List.of(p.tag("dq", p.sequence(p.literal("\""), p.literal(needle), p.literal("\"")))))));
        return parseAnywhere(parser, haystack).success();
    }

    private void analyzeJsonNativeParallelCalls() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCall())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCall(), secondToolCall())));
        if (c == null) return;
        String secondCall = c.diff.right;
        if (!sectionStart.isEmpty() && secondCall.contains(sectionStart)) {
            perCallStart = sectionStart;
            perCallEnd = sectionEnd;
            sectionStart = "";
            sectionEnd = "";
        }
    }

    @SuppressWarnings("unchecked")
    private void analyzeJsonNative(String clean, String funNeedle, String argNeedle) {
        // the calls may not have OpenAI's structure
        int jsonStart = clean.indexOf('{');
        int jsonEnd = clean.lastIndexOf('}');
        String cut = substr(clean, jsonStart, jsonEnd - jsonStart + 1);
        Object parsed = Json.parse(cut);
        if (parsed instanceof Map<?, ?> callStruct) {
            for (Map.Entry<String, Object> el : ((Map<String, Object>) callStruct).entrySet()) {
                if (el.getKey().equals(funNeedle)) {
                    // the function's name is the key, and its value the arguments
                    funNameIsKey = true;
                    nameField = "";
                    argsField = "";
                } else {
                    if (el.getValue() instanceof Map<?, ?> inner && !Json.write(inner).contains(argNeedle)) {
                        functionField = el.getKey();
                        for (Map.Entry<String, Object> sub : ((Map<String, Object>) inner).entrySet()) {
                            registerField(el.getKey(), sub.getKey(), sub.getValue(), funNeedle, argNeedle);
                        }
                    }
                    registerField("", el.getKey(), el.getValue(), funNeedle, argNeedle);
                }
            }
        }
        PegArena arrayParser = tagged(p -> p.sequence(tagSpace(p, "pre", p.literal("["), p.space()), p.literal(cut),
                tagSpace(p, "post", p.space(), p.literal("]"))));
        Tagged arrayResult = parseAnywhere(arrayParser, clean);
        if (arrayResult.success()) {
            toolsArrayWrapped = true;
            jsonStart -= arrayResult.tag("pre").length();
            jsonEnd += arrayResult.tag("post").length();
        }
        jsonEnd++; // past the closing character, for the end marker

        record Located(long pos, String field) {}
        List<Located> located = new ArrayList<>();
        for (String field : new String[] {nameField, argsField, idField, genIdField}) {
            if (field.isEmpty()) continue;
            int pos = clean.indexOf(field);
            located.add(new Located(pos < 0 ? Long.MAX_VALUE : pos, field));
        }
        located.sort(Comparator.comparingLong(Located::pos).thenComparing(Located::field));
        for (Located l : located) parameterOrder.add(l.field);
        sectionStart = trimLeading(substr(clean, 0, jsonStart));
        sectionEnd = trim(substrFrom(clean, jsonEnd));
        // an array's closing bracket is part of the array, not an end marker
        if (toolsArrayWrapped && sectionEnd.equals("]")) sectionEnd = "";
    }

    private void registerField(String prefix, String key, Object value, String funNeedle, String argNeedle) {
        String name = !prefix.isEmpty() ? prefix + "." + key : key;
        if (value instanceof String s && s.contains("call0000")) {
            idField = name;
        } else if (value instanceof String s && s.equals(funNeedle)) {
            nameField = name;
        } else if (Json.write(value).contains(argNeedle)) {
            // the arguments, as a string or as an object
            argsField = name;
        } else if (key.contains("id")) {
            // most likely a generated id
            genIdField = name;
        }
    }

    private void analyzeNonJson(String clean, String funNeedle) {
        // is the function's name in a tag, or on its own?
        PegArena funMarkerParser = tagged(p -> p.tag("fun_marker", p.choice(
                p.sequence(p.tag("fun_pre", p.sequence(p.literal("<"), p.untilOneOf(List.of(">", funNeedle)))), p.literal(funNeedle),
                        p.tag("fun_post", p.sequence(p.negate(p.sequence(p.space(), p.literal("<"))), p.until(">"), p.literal(">"))), p.space()),
                p.sequence(p.tag("fun_pre", p.sequence(p.literal("["), p.untilOneOf(List.of("]", funNeedle)))), p.literal(funNeedle),
                        p.tag("fun_post", p.sequence(p.negate(p.sequence(p.space(), p.literal("["), p.until("]"), p.literal("]"))), p.space()))))));
        Tagged funResult = parseAnywhere(funMarkerParser, clean);
        String funMarker = funResult.success() ? funResult.tag("fun_marker") : funNeedle;
        // up to two markers, then everything up to the function's marker is the name's prefix
        PegArena perToolParser = tagged(p -> p.sequence(tagSpace(p, "sec_start", p.marker(), p.space()), tagSpace(p, "call_start", p.marker(), p.space()),
                p.tag("fun_pre", p.until(funMarker)), p.literal(funMarker), p.tag("rest", p.rest())));
        PegArena sectionParser = tagged(p -> p.sequence(tagSpace(p, "sec_start", p.marker(), p.space()), p.literal(funMarker), p.tag("rest", p.rest())));
        Tagged result = parseAnywhere(perToolParser, clean);
        Tagged resultEnd;
        if (result.success()) {
            PegArena doubleCloser = tagged(p -> p.sequence(tagSpace(p, "call_end", p.marker(), p.space()), tagSpace(p, "sec_end", p.marker(), p.space()), p.end()));
            resultEnd = parseAnywhere(doubleCloser, result.tag("rest"));
            namePrefix = funResult.tag("fun_pre") + namePrefix;
        } else {
            result = parseAnywhere(sectionParser, clean);
            PegArena singleCloser = tagged(p -> p.sequence(tagSpace(p, "sec_end", p.marker(), p.space()), p.end()));
            resultEnd = parseAnywhere(singleCloser, result.tag("rest"));
        }
        perCallStart = result.tag("call_start");
        perCallEnd = resultEnd.tag("call_end");
        sectionStart = result.tag("sec_start");
        sectionEnd = resultEnd.tag("sec_end");
    }

    private void checkPerCallMarkers() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCall())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCall(), secondToolCall())));
        if (c == null) return;
        Diff common = diffSplit(c.diff.suffix, c.diff.right);
        String secondTool = trimLeading(common.right);
        if (!sectionStart.isEmpty() && secondTool.startsWith(sectionStart)) {
            perCallStart = sectionStart;
            perCallEnd = sectionEnd;
            sectionStart = "";
            sectionEnd = "";
        }
        if (!perCallEnd.isEmpty()) {
            int one = count(c.outputA, perCallEnd);
            int two = count(c.outputB, perCallEnd);
            if (one > 0 && one == two) {
                sectionEnd = perCallEnd;
                perCallEnd = "";
            }
        }
    }

    private static int count(String haystack, String needle) {
        int n = 0;
        for (int pos = haystack.indexOf(needle); pos >= 0; pos = haystack.indexOf(needle, pos + needle.length())) n++;
        return n;
    }

    private void extractFunctionMarkers() {
        Map<String, Object> noCall = assistant(ASSISTANT_MSG);
        Params a = params(list(user(), assistantWithCalls("", firstToolCall())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", secondToolCall())));
        if (c == null) return;
        Diff diff = c.diff;
        if (!diff.left.contains(FUN_FIRST) || !diff.right.contains(FUN_SECOND)) return;

        String prefixMarker = !perCallStart.isEmpty() ? perCallStart : sectionStart;
        if (!prefixMarker.isEmpty() && diff.prefix.lastIndexOf(prefixMarker) >= 0) {
            namePrefix = diff.prefix.substring(diff.prefix.lastIndexOf(prefixMarker) + prefixMarker.length());
        }

        // the name's prefix and suffix in diff.left, up to the next marker
        PegArena nameParser = tagged(p -> p.sequence(p.tag("pre", p.until(FUN_FIRST)), p.literal(FUN_FIRST),
                p.tag("post", p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())))));
        Tagged nameResult = parseAndExtract(nameParser, diff.left);
        if (nameResult.success()) {
            namePrefix += nameResult.tag("pre");
            nameSuffix = nameResult.tag("post");
        }

        // the rest of the name's suffix, in diff.suffix before the arguments
        if (toolMode == ToolFormat.TAG_WITH_JSON) {
            // up to the first { or [ outside a marker, with the markers on the way, if a marker follows the JSON
            PegArena suffixParser = tagged(p -> {
                Parser nonJson = p.choice(p.marker(), p.sequence(p.negate(p.literal("{")), p.negate(p.literal("[")), p.any()));
                Parser afterJson = p.sequence(p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())), p.marker());
                return p.sequence(p.tag("ext", p.zeroOrMore(nonJson)), afterJson);
            });
            Tagged suffixResult = parseAndExtract(suffixParser, diff.suffix);
            if (suffixResult.success()) nameSuffix += suffixResult.tag("ext");
        } else {
            // up to the first marker, which starts an argument
            PegArena suffixParser = tagged(p -> p.tag("ext", p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any()))));
            Tagged suffixResult = parseAndExtract(suffixParser, diff.suffix);
            if (suffixResult.success()) {
                String ext = suffixResult.tag("ext");
                nameSuffix += ext;
                Function<PegBuilder, Parser> argStart = p -> p.sequence(p.marker(), p.space(), p.choice(p.literal(ARG_FIRST), p.literal(ARG_SECOND)));
                PegArena sepParser = tagged(p -> p.sequence(p.tag("sep", p.zeroOrMore(p.sequence(p.negate(argStart.apply(p)), p.any()))), argStart.apply(p)));
                Tagged sepResult = parseAndExtract(sepParser, substrFrom(diff.suffix, ext.length()));
                if (sepResult.success()) argsSeparator = trim(sepResult.tag("sep"));
            }
        }

        // the closer, between the last argument and the call's or the section's end marker
        String suffixMarker = !perCallEnd.isEmpty() ? perCallEnd : sectionEnd;
        String closerSuffix = "";
        if (suffixMarker.isEmpty()) {
            // compare with a message without calls
            Comparison noTool = compare(a, a.messages(user(), noCall));
            if (noTool != null) {
                int at = noTool.diff.left.indexOf("YYYY");
                closerSuffix = substrFrom(noTool.diff.left, at < 0 ? 3 : at + 4);
            }
        } else {
            int at = diff.suffix.indexOf(suffixMarker);
            closerSuffix = at < 0 ? diff.suffix : diff.suffix.substring(0, at);
        }
        if (!closerSuffix.isEmpty()) {
            if (toolMode == ToolFormat.TAG_WITH_TAGGED) {
                // after the last value, skip the argument's closing marker, and the rest closes the call
                PegArena closer = tagged(p -> p.sequence(p.until("YYYY"), p.literal("YYYY"), p.space(), p.marker(), p.space(), p.tag("close", p.rest())));
                Tagged closeResult = parseAndExtract(closer, closerSuffix);
                if (closeResult.success()) functionClose = closeResult.tag("close");
            } else if (toolMode == ToolFormat.TAG_WITH_JSON) {
                // after the last value, past the end of the JSON arguments
                PegArena closer = tagged(p -> p.sequence(p.until("YYYY"), p.literal("YYYY"), p.tag("post_val", p.rest())));
                Tagged closeResult = parseAndExtract(closer, closerSuffix);
                if (closeResult.success()) {
                    String post = closeResult.tag("post_val");
                    int pos = Math.max(post.lastIndexOf('}'), post.lastIndexOf(']'));
                    if (pos >= 0 && pos < post.length() - 1) functionClose = trimLeading(post.substring(pos + 1));
                }
            }
        }
        functionClose = trimLeading(functionClose);
    }

    private void extractArgumentNameMarkers() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCallOneArg())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCallOtherArg())));
        if (c == null) return;
        Diff diff = c.diff;
        if (diff.left.isEmpty() || diff.right.isEmpty()) return;
        // find the names on both sides, and what is around them
        PegArena leftParser = tagged(p -> p.sequence(p.tag("pre", p.until(ARG_FIRST)), p.literal(ARG_FIRST),
                p.tag("suffix", p.untilOneOf(List.of("\"", "X")))));
        PegArena rightParser = tagged(p -> p.sequence(p.tag("pre", p.until(ARG_SECOND)), p.literal(ARG_SECOND),
                p.tag("suffix", p.untilOneOf(List.of("\"", "Y")))));
        Tagged left = parseAnywhere(leftParser, diff.left);
        Tagged right = parseAnywhere(rightParser, diff.right);
        if (left.success() && right.success() && !left.tag("pre").isEmpty() && left.tag("pre").equals(right.tag("pre"))
                && left.tag("suffix").equals(right.tag("suffix"))) {
            // the name is in a structure, such as a JSON key
            argNamePrefix = left.tag("pre");
            argNameSuffix = left.tag("suffix");
        } else if (diff.left.startsWith(ARG_FIRST) && diff.right.startsWith(ARG_SECOND)) {
            // the name is at the start of the diff, after the last marker in diff.prefix
            PegArena preParser = tagged(p -> {
                Parser lastMarker = p.sequence(p.marker(), p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())), p.end());
                return p.sequence(p.zeroOrMore(p.sequence(p.negate(lastMarker), p.any())), p.tag("name_prefix", lastMarker));
            });
            Tagged preResult = parseAndExtract(preParser, diff.prefix);
            argNamePrefix = preResult.success() ? preResult.tag("name_prefix") : diff.prefix;
            // the suffix runs from after the name to the first marker, in diff.left or in diff.suffix
            String afterFirst = diff.left.substring(ARG_FIRST.length()) + diff.suffix;
            PegArena suffixParser = tagged(p -> p.tag("suffix", p.sequence(p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())), p.marker(), p.space())));
            Tagged suffixResult = parseAnywhere(suffixParser, afterFirst);
            if (suffixResult.success()) argNameSuffix = suffixResult.tag("suffix");
        }
    }

    private void extractArgumentValueMarkers() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCallOneArg())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCallOneArgOtherVal())));
        if (c == null) return;
        Diff diff = c.diff;
        if (!diff.left.equals("XXXX") || !diff.right.equals("YYYY")) return;
        String nameEnding = ARG_FIRST + argNameSuffix;
        String prefix = diff.prefix;
        if (prefix.lastIndexOf(nameEnding) >= 0) prefix = prefix.substring(prefix.lastIndexOf(nameEnding) + nameEnding.length());
        if (!prefix.isEmpty()) {
            // the last marker, with any text after it
            PegArena prefixParser = tagged(p -> {
                Parser lastMarker = p.sequence(p.marker(), p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())), p.end());
                return p.sequence(p.zeroOrMore(p.sequence(p.negate(lastMarker), p.any())), p.tag("val_prefix", lastMarker));
            });
            Tagged preResult = parseAndExtract(prefixParser, prefix);
            argValuePrefix = preResult.success() ? preResult.tag("val_prefix") : prefix;
        }
        String valueSuffix = diff.suffix;
        if (!functionClose.isEmpty()) {
            int at = valueSuffix.indexOf(functionClose);
            if (at >= 0) valueSuffix = valueSuffix.substring(0, at);
        } else if (!perCallEnd.isEmpty() || !sectionEnd.isEmpty()) {
            String endMarker = !perCallEnd.isEmpty() ? perCallEnd : sectionEnd;
            int at = valueSuffix.indexOf(endMarker);
            if (at >= 0) valueSuffix = valueSuffix.substring(0, at);
        }
        if (!trim(valueSuffix).isEmpty()) argValueSuffix = valueSuffix;
    }

    private void extractArgumentSeparator() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCallOneArg())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCall())));
        if (c == null) return;
        if (!c.diff.right.isEmpty()) argSeparator = untilCommonPrefix(c.diff.right, ARG_FIRST, ARG_SECOND);
    }

    private static String findLastMarker(String s) {
        PegArena parser = tagged(p -> {
            Parser last = p.sequence(p.marker(), p.zeroOrMore(p.sequence(p.negate(p.marker()), p.any())), p.end());
            return p.sequence(p.zeroOrMore(p.sequence(p.negate(last), p.any())), p.tag("m", p.marker()));
        });
        Tagged result = parseAnywhere(parser, s);
        return result.success() ? result.tag("m") : "";
    }

    private static String findFirstMarker(String s) {
        PegArena parser = tagged(p -> p.tag("m", p.marker()));
        Tagged result = parseAnywhere(parser, s);
        return result.success() ? result.tag("m") : "";
    }

    private void extractCallIdMarkers() {
        Params a = params(list(user(), assistantWithCalls("", firstToolCall())), true, false, true);
        Comparison c = compare(a, a.messages(user(), assistantWithCalls("", firstToolCallAltId())));
        if (c == null) return;
        Diff diff = c.diff;
        if (diff.left.isEmpty() && diff.right.isEmpty()) return;

        String commonIdPart = CALL_ID_001.substring(0, commonPrefixLength(CALL_ID_001, CALL_ID_999));
        // the function's name is before the id normally, and after it when the id comes first
        int funcInPrefix = diff.prefix.lastIndexOf(FUN_FIRST);
        int funcInSuffix = diff.suffix.indexOf(FUN_FIRST);

        if (funcInPrefix >= 0 && funcInSuffix < 0) {
            int argsInPrefix = diff.prefix.indexOf('{', funcInPrefix);
            int argsInSuffix = diff.suffix.indexOf('{');
            if (argsInSuffix >= 0 && argsInPrefix < 0) {
                // the arguments come after, so the id is between the name and the arguments
                callIdPos = CallIdPosition.BETWEEN_FUNC_AND_ARGS;
                // the marker right before the id, with no marker between
                String afterFunc = diff.prefix.substring(funcInPrefix + FUN_FIRST.length());
                PegArena idPrefixParser = tagged(p -> p.sequence(p.tag("prefix", p.marker()),
                        p.zeroOrMore(p.sequence(p.negate(p.marker()), p.negate(p.literal(commonIdPart)), p.any())), p.literal(commonIdPart)));
                Tagged idResult = parseAnywhere(idPrefixParser, afterFunc);
                callIdPrefix = idResult.success() ? idResult.tag("prefix") : findLastMarker(afterFunc);
                // the first marker in the suffix before the arguments
                PegArena suffixParser = tagged(p -> p.sequence(p.zeroOrMore(p.sequence(p.negate(p.marker()), p.negate(p.literal("{")), p.any())),
                        p.tag("suffix", p.marker())));
                Tagged suffixResult = parseAnywhere(suffixParser, diff.suffix);
                if (suffixResult.success()) callIdSuffix = suffixResult.tag("suffix");
            } else if (argsInPrefix >= 0) {
                // the arguments come before, so the id is after them
                callIdPos = CallIdPosition.POST_ARGS;
                String afterArgs = diff.prefix.substring(argsInPrefix);
                int closingBrace = afterArgs.lastIndexOf('}');
                if (closingBrace >= 0) callIdPrefix = findLastMarker(afterArgs.substring(closingBrace + 1));
                callIdSuffix = findFirstMarker(diff.suffix);
            }
        } else if (funcInSuffix >= 0 && funcInPrefix < 0) {
            // the id comes before the function's name
            callIdPos = CallIdPosition.PRE_FUNC_NAME;
            callIdPrefix = findLastMarker(diff.prefix);
            callIdSuffix = findFirstMarker(diff.suffix.substring(0, funcInSuffix));
        }

        if (callIdPrefix.equals(argsEnd)) callIdPrefix = "";
        if (callIdSuffix.equals(argsStart)) callIdSuffix = "";
        // with an id, the call's end marker may have taken in the id's suffix and the arguments
        if (callIdPos != CallIdPosition.NONE && !callIdSuffix.isEmpty() && perCallEnd.startsWith(callIdSuffix)) perCallEnd = "";
    }

    private String detectAssistantStartMarker() {
        Params a = params(list(user()), false, false, true);
        Comparison c = compare(a, a.messages(user(), assistant(ASSISTANT_MSG)));
        if (c == null) return "";
        String message = c.diff.right;
        int at = message.indexOf(ASSISTANT_MSG);
        String prefix = substr(message, 0, at);
        if (!reasoningStart.isEmpty() && prefix.contains(trim(reasoningStart))) prefix = prefix.substring(0, prefix.indexOf(trim(reasoningStart)));
        if (!reasoningEnd.isEmpty() && prefix.contains(trim(reasoningEnd))) prefix = prefix.substring(0, prefix.indexOf(trim(reasoningEnd)));
        return trim(prefix);
    }

    private String detectUserStartMarker() {
        Map<String, Object> asst = assistant(ASSISTANT_MSG);
        Map<String, Object> userTwo = obj("role", "user", "content", USER_MSG_TWO);
        Params a = params(list(), false, false, true);
        Comparison c = compare(a, a.messages(user()));
        if (c == null) {
            // the template may refuse no messages
            a = params(list(userTwo, asst), false, false, true);
            c = compare(a, a.messages(obj("role", "user", "content", USER_MSG_TWO), assistant(ASSISTANT_MSG), user()));
            if (c == null) return "";
        }
        String message = c.diff.right;
        if (message.contains(ASSISTANT_MSG)) message = message.substring(message.indexOf(ASSISTANT_MSG) + ASSISTANT_MSG.length());
        int at = message.indexOf(USER_MSG);
        String candidate = substr(message, 0, at);
        StringBuilder result = new StringBuilder();
        boolean seenMarker = false;
        for (Segment m : segmentize(candidate)) {
            String lower = m.value.toLowerCase(Locale.ROOT);
            // probably an end marker, when it comes first
            if (m.type == SegmentType.MARKER && !seenMarker && (lower.contains("end") || lower.contains("close"))) continue;
            if (m.type == SegmentType.TEXT && !seenMarker && trim(m.value).isEmpty()) continue;
            seenMarker |= m.type == SegmentType.MARKER;
            result.append(m.value);
        }
        return trim(result.toString());
    }

    private void collectPreservedTokens() {
        for (String token : new String[] {reasoningStart, reasoningEnd, contentStart, contentEnd, sectionStart, sectionEnd, perCallStart, perCallEnd,
                namePrefix, nameSuffix, argsSeparator, functionClose, argsStart, argsEnd, argNamePrefix, argNameSuffix, argSeparator,
                argValuePrefix, argValueSuffix, callIdPrefix, callIdSuffix}) {
            String t = trim(token);
            if (!t.isEmpty() && !preservedTokens.contains(t)) preservedTokens.add(t);
        }
    }

    /** llama.cpp's fixes for templates that the analysis gets wrong */
    private void applyWorkarounds(String src) {
        // Old Qwen reasoning templates, which do not show reasoning but should still have it
        if (src.contains("content.split('</think>')") && !src.contains("reasoning_content") && !src.contains("<SPECIAL_12>")
                && reasoningMode == ReasoningMode.NONE) {
            reasoningMode = ReasoningMode.TAG_BASED;
            reasoningStart = "<think>";
            reasoningEnd = "</think>";
            preservedTokens.add("<think>");
            preservedTokens.add("</think>");
        }
        // Granite 3.3, with separate reasoning and content markers
        if (src.contains("Write your thoughts between <think></think> and write your response between <response></response>")) {
            reasoningMode = ReasoningMode.TAG_BASED;
            reasoningStart = "<think>";
            reasoningEnd = "</think>";
            preservedTokens.add("<think>");
            preservedTokens.add("</think>");
            contentMode = ContentMode.WRAPPED_WITH_REASONING;
            contentStart = "<response>";
            contentEnd = "</response>";
            preservedTokens.add("<response>");
            preservedTokens.add("</response>");
        }
        // Cohere Command R+, with the content in <|CHATBOT_TOKEN|>...<|END_OF_TURN_TOKEN|>
        if (src.contains("<|CHATBOT_TOKEN|>") && src.contains("<|END_OF_TURN_TOKEN|>") && contentStart.isEmpty()) {
            contentMode = ContentMode.ALWAYS_WRAPPED;
            contentStart = "<|CHATBOT_TOKEN|>";
            contentEnd = "<|END_OF_TURN_TOKEN|>";
            preservedTokens.add("<|CHATBOT_TOKEN|>");
            preservedTokens.add("<|END_OF_TURN_TOKEN|>");
            userStart = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>";
        }
        // Functionary, with no tool call section markers
        if (src.contains("set has_code_interpreter = tools | selectattr(\"type\", \"equalto\", \"code_interpreter\") | list | length > 0")) {
            contentMode = ContentMode.PLAIN;
            contentEnd = "";
            namePrefix = "";
            sectionStart = "";
            sectionEnd = "";
            perCallStart = "<function=";
            perCallEnd = "</function>";
            functionClose = "";
            preservedTokens.clear();
            preservedTokens.addAll(List.of("<|eot_id|>", "<|eom_id|>", "<function=", ">", "</function>"));
        }
        // DeepSeek-R1-Distill-Qwen
        if (src.contains("{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>'")) {
            sectionStart = "<｜tool▁calls▁begin｜>";
            sectionEnd = "<｜tool▁calls▁end｜>";
            perCallStart = "<｜tool▁call▁begin｜>function";
            namePrefix = "<｜tool▁sep｜>";
            perCallEnd = "<｜tool▁call▁end｜>";
            functionClose = "```";
        }
        // Nemotron Nano v2
        if (src.contains("<SPECIAL_10>") && src.contains("<SPECIAL_11>") && src.contains("<SPECIAL_12>") && src.contains("<TOOL_RESPONSE>")) {
            toolMode = ToolFormat.JSON_NATIVE;
            sectionStart = "";
            sectionEnd = "";
            perCallStart = "<TOOLCALL>";
            perCallEnd = "</TOOLCALL>";
            toolsArrayWrapped = true;
            contentMode = ContentMode.PLAIN;
            contentStart = "";
            contentEnd = "";
            reasoningMode = ReasoningMode.TAG_BASED;
            reasoningStart = "<think>\n";
            reasoningEnd = "</think>";
            assistantStart = "<SPECIAL_11>Assistant";
            userStart = "<SPECIAL_11>User";
            preservedTokens.clear();
            preservedTokens.addAll(List.of("<SPECIAL_11>", "</think>", "<TOOLCALL>", "</TOOLCALL>"));
        }
        // Fireworks
        if (src.contains("{%- set system_prompt = '<|start_header_id|>' + 'system' + '<|end_header_id|>\\n\\n'"
                + " + message['content'] | trim + '\\n' + system_prompt_suffix + '<|eot_id|>' -%}")) {
            assistantStart = "<|start_header_id|>assistant<|end_header_id|>";
            userStart = "<|start_header_id|>user<|end_header_id|>";
        }
        // Solar Open
        if (src.contains("<|begin|>assistant<|think|><|end|>")) assistantStart = "<|begin|>assistant";
        // Apriel 1.6
        if (src.contains("if not loop.last and '[BEGIN FINAL RESPONSE]' in asst_text")) {
            userStart = "<|begin_user|>";
            assistantStart = "<|begin_assistant|>";
        }
        // Templates that describe the JSON {name, parameters} format, but whose models write OpenAI's function wrapper
        if (src.contains("Respond in the format {\"name\": function name") && src.contains("Do not use variables.")) {
            openaiWrapperTrigger = true;
        }
        // Laguna: the template writes reasoning and argument tags with whitespace that the model does not
        if (src.contains("laguna_glm_thinking")) {
            reasoningStart = trim(reasoningStart);
            reasoningEnd = trim(reasoningEnd);
            argValuePrefix = trim(argValuePrefix);
            argValueSuffix = trim(argValueSuffix);
            argSeparator = trim(argSeparator);
            tolerateIntertagWhitespace = true;
            // after tool calls, the model can spell out its end token as text
            additionalStops.add("</assistant>");
        }
        // Bailing V3
        if (src.contains("Bailing V3 chat template")) {
            argValueSuffix = trim(argValueSuffix);
            tolerateIntertagWhitespace = true;
        }
    }

    // ---- building the parser, as in chat-auto-parser-generator.cpp ----
    
    /** What the parser is built for */
    record BuildInputs(List<Object> tools, ToolChoice toolChoice, Object jsonSchema, boolean parallelToolCalls, boolean extractReasoning) {
        boolean hasTools() {
            return tools != null && !tools.isEmpty();
        }
        
        boolean hasResponseFormat() {
            return jsonSchema instanceof Map<?, ?> m && !m.isEmpty();
        }
    }
    
    private record Context(ChatPegBuilder p, BuildInputs inputs, Parser reasoningParser, boolean extractingReasoning) {}
    
    PegArena buildParser(BuildInputs inputs, String generationPrompt) {
        return ChatPegBuilder.build(PegTokens.NONE, p -> {
            boolean extracting = inputs.extractReasoning() && reasoningMode != ReasoningMode.NONE;
            Context ctx = new Context(p, inputs, reasoningParser(p, extracting), extracting);
            Parser parser;
            boolean pureContent = reasoningMode == ReasoningMode.NONE;
            if (inputs.hasResponseFormat()) {
                Parser responseFormat = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.jsonSchema(), false)));
                parser = ctx.reasoningParser.plus(p.space()).plus(p.choice(
                        p.literal("```json").plus(p.space()).plus(responseFormat).plus(p.space()).plus(p.literal("```")),
                        p.space().plus(responseFormat).plus(p.space()))).plus(p.end());
                pureContent = false;
            } else if (inputs.hasTools() && !inputs.toolChoice().isNone() && caps.supportsToolCalls()) {
                parser = toolParser(ctx);
                pureContent = false;
            } else {
                parser = contentParser(ctx);
            }
            Parser prefix = p.prefix(generationPrompt, trim(reasoningStart));
            return pureContent ? prefix.plus(parser) : prefix.then(parser);
        });
    }
    
    private Parser reasoningParser(ChatPegBuilder p, boolean extracting) {
        if (!extracting) return p.eps();
        if ((reasoningMode == ReasoningMode.TAG_BASED || reasoningMode == ReasoningMode.TOOLS_ONLY) && !reasoningEnd.isEmpty()) {
            if (!reasoningStart.isEmpty()) {
                return p.optional(p.optspace(reasoningStart).plus(p.reasoning(p.until(trim(reasoningEnd)))).plus(p.optspace(reasoningEnd)));
            }
            return p.optional(p.reasoning(p.until(trim(reasoningEnd))).plus(p.optspace(reasoningEnd)));
        }
        return p.eps();
    }
    
    private Parser contentParser(Context ctx) {
        ChatPegBuilder p = ctx.p;
        if (contentAlwaysWrapped()) {
            if (ctx.extractingReasoning) {
                return ctx.reasoningParser.plus(contentStart).plus(p.content(p.until(contentEnd))).plus(contentEnd).plus(p.end());
            }
            return p.content(p.until(contentStart)).plus(contentStart).plus(p.content(p.until(contentEnd))).plus(contentEnd).plus(p.end());
        }
        return ctx.reasoningParser.plus(p.content(p.rest())).plus(p.end());
    }
    
    private Parser optionalWrappedContent(Context ctx) {
        ChatPegBuilder p = ctx.p;
        if (contentAlwaysWrapped()) return p.optional(p.literal(contentStart).plus(p.content(p.until(contentEnd))).plus(contentEnd));
        return p.eps();
    }
    
    private Parser toolParser(Context ctx) {
        return switch (toolMode) {
            case JSON_NATIVE -> jsonNativeParser(ctx);
            case TAG_WITH_JSON -> tagJsonParser(ctx);
            case TAG_WITH_TAGGED -> tagTaggedParser(ctx);
            // llama.cpp logs that the template's tool calls were not understood
            case NONE -> ctx.p.eps();
        };
    }
    
    private Parser jsonNativeParser(Context ctx) {
        ChatPegBuilder p = ctx.p;
        BuildInputs inputs = ctx.inputs;
        String name = nameField;
        String args = argsField;
        if (!functionField.isEmpty() && !functionField.equals("function") && !name.contains(".")) {
            name = functionField + "." + name;
            args = functionField + "." + args;
        }
        ChatPegBuilder.JsonToolsOptions options = new ChatPegBuilder.JsonToolsOptions();
        options.nameKey = name;
        options.argsKey = args;
        options.arrayWrapped = toolsArrayWrapped;
        options.functionIsKey = funNameIsKey;
        options.callIdKey = idField;
        options.genCallIdKey = genIdField;
        options.parametersOrder = List.copyOf(parameterOrder);
        options.acceptOpenaiWrapper = openaiWrapperTrigger;
        options.toolChoice = inputs.toolChoice();
        boolean force = inputs.toolChoice().isRequired();
        Parser tools = p.eps();
        if (sectionStart.isEmpty() && !perCallStart.isEmpty()) {
            Parser single = p.standardJsonTools(perCallStart, perCallEnd, inputs.tools(), inputs.parallelToolCalls(), force, options);
            tools = p.triggerRule("tool-calls", p.oneOrMore(single.plus(p.space())));
        } else {
            tools = p.standardJsonTools(sectionStart, sectionEnd, inputs.tools(), inputs.parallelToolCalls(), force, options);
        }
        if (contentAlwaysWrapped()) {
            return ctx.reasoningParser.plus(optionalWrappedContent(ctx)).plus(tools).plus(p.end());
        }
        String toolStart = !sectionStart.isEmpty() ? sectionStart : !perCallStart.isEmpty() ? perCallStart : "{";
        return ctx.reasoningParser.plus(p.optional(p.content(p.until(toolStart)))).plus(tools).plus(p.end());
    }
    
    private Parser funcParser(ChatPegBuilder p, String name, Parser callIdSection, boolean haveCallId, Parser args, Parser atomicPeek) {
        Parser open = p.toolOpen(p.literal(namePrefix).plus(p.toolName(p.literal(name))).plus(nameSuffix));
        boolean matchedAtomic = false;
        Parser func = p.eps();
        if (!argsSeparator.isEmpty()) open = open.plus(p.space()).plus(p.literal(argsSeparator));
        if (!nameSuffix.isEmpty()) {
            func = open.plus(callIdSection).plus(p.space()).plus(args);
            matchedAtomic = true;
        } else if (haveCallId) {
            func = p.atomic(open.plus(callIdSection)).plus(p.space()).plus(args);
            matchedAtomic = true;
        } else if (atomicPeek != null) {
            func = p.atomic(open.plus(callIdSection).plus(p.space()).plus(atomicPeek)).plus(args);
            matchedAtomic = true;
        } else {
            func = open.plus(callIdSection).plus(p.space()).plus(args);
        }
        if (!functionClose.isEmpty()) {
            func = func.plus(p.space()).plus(p.toolClose(p.literal(functionClose)));
        } else if (!perCallEnd.isEmpty()) {
            Parser closePeek = tolerateIntertagWhitespace ? p.peek(p.space().plus(p.literal(perCallEnd))) : p.peek(p.literal(perCallEnd));
            func = func.plus(p.toolClose(closePeek));
        } else {
            // closes the call for the mapper
            func = func.plus(p.toolClose(p.space()));
        }
        if (!matchedAtomic) func = p.atomic(func);
        return func;
    }
    
    private Parser tagJsonParser(Context ctx) {
        ChatPegBuilder p = ctx.p;
        BuildInputs inputs = ctx.inputs;
        Parser[] choice = {p.choice()};
        ChatPegBuilder.forEachTool(inputs.tools(), inputs.toolChoice(), (index, tool) -> {
            Map<String, Object> func = ChatPegBuilder.object(tool.get("function"));
            String name = (String) func.get("name");
            Map<String, Object> schema = ChatPegBuilder.toolParameters(func);
            boolean haveCallId = false;
            Parser callIdSection = p.eps();
            if (callIdPos == CallIdPosition.BETWEEN_FUNC_AND_ARGS && !callIdPrefix.isEmpty() && (!callIdSuffix.isEmpty() || !argsStart.isEmpty())) {
                if (!callIdSuffix.isEmpty()) {
                    callIdSection = p.optional(p.literal(callIdPrefix).plus(p.toolId(p.until(callIdSuffix)))).plus(callIdSuffix);
                } else {
                    callIdSection = p.optional(p.literal(callIdPrefix).plus(p.toolId(p.until(argsStart))));
                }
                haveCallId = true;
            }
            Parser args = p.toolArgs(p.schema(p.json(), "tool-" + index + "-schema", schema, false));
            if (!argsStart.isEmpty()) args = p.literal(argsStart).plus(args);
            if (!argsEnd.isEmpty()) args = args.plus(p.literal(argsEnd));
            Parser atomicPeek = !argsStart.isEmpty() ? p.peek(p.literal(argsStart)) : null;
            Parser f = funcParser(p, name, callIdSection, haveCallId, args, atomicPeek);
            choice[0] = choice[0].or(p.rule("tool-" + index, f));
        });
        Parser toolChoice = choice[0];
        Parser toolCalls;
        if (!perCallStart.isEmpty()) {
            Parser wrapped = p.literal(perCallStart).plus(toolChoice).plus(perCallEnd);
            if (inputs.parallelToolCalls()) {
                toolCalls = p.triggerRule("tool-call", wrapped.plus(p.zeroOrMore(p.space().plus(wrapped))));
            } else {
                toolCalls = p.triggerRule("tool-call", wrapped);
            }
            if (!sectionStart.isEmpty()) {
                toolCalls = p.triggerRule("tool-calls", p.literal(sectionStart).plus(p.space()).plus(toolCalls).plus(p.space())
                        .plus(sectionEnd.isEmpty() ? p.end() : p.literal(sectionEnd)));
            }
        } else {
            String separator = ", ";
            if (inputs.parallelToolCalls()) {
                toolCalls = p.triggerRule("tool-call", p.literal(sectionStart).plus(toolChoice).plus(p.zeroOrMore(p.literal(separator).plus(toolChoice)))
                        .plus(sectionEnd));
            } else {
                toolCalls = p.triggerRule("tool-call", p.literal(sectionStart).plus(toolChoice).plus(sectionEnd));
            }
        }
        if (!inputs.toolChoice().isRequired()) toolCalls = p.optional(toolCalls);
        String trigger = !sectionStart.isEmpty() ? sectionStart : perCallStart;
        Parser before = trigger.isEmpty() ? p.eps() : p.until(trigger);
        return ctx.reasoningParser.plus(p.optional(p.content(before))).plus(toolCalls).plus(p.end());
    }
    
    private Parser tagTaggedParser(Context ctx) {
        ChatPegBuilder p = ctx.p;
        BuildInputs inputs = ctx.inputs;
        boolean rawStrings = !argValueSuffix.isEmpty();
        Parser untilSuffix = rawStrings ? p.rule("until-suffix", p.until(argValueSuffix)) : p.eps();
        Parser[] choice = {p.choice()};
        ChatPegBuilder.forEachTool(inputs.tools(), inputs.toolChoice(), (index, tool) -> {
            Map<String, Object> func = ChatPegBuilder.object(tool.get("function"));
            String name = (String) func.get("name");
            List<Parser> required = new ArrayList<>();
            List<Parser> optional = new ArrayList<>();
            JsonSchema doc = JsonSchema.of(ChatPegBuilder.toolParameters(func));
            if (doc.root.kind == JsonSchema.Kind.OBJECT) {
                for (int i = 0; i < doc.root.properties.size(); i++) {
                    JsonSchema.Property param = doc.root.properties.get(i);
                    Parser value;
                    if (rawStrings && param.schema().mayBeString()) {
                        value = p.through(p.toolArgStringValue(untilSuffix), p.toolArgClose(p.literal(argValueSuffix)));
                    } else {
                        value = p.toolArgJsonValue(p.schema(p.json(), "tool-" + index + "-arg-" + i + "-schema", param.schema()))
                                .plus(p.toolArgClose(p.literal(argValueSuffix)));
                    }
                    Parser arg = p.toolArg(p.toolArgOpen(p.literal(argNamePrefix).plus(p.toolArgName(p.literal(param.name()))).plus(argNameSuffix))
                            .plus(argValuePrefix).plus(value));
                    Parser named = p.rule("tool-" + index + "-arg-" + i, arg);
                    if (param.required()) required.add(named);
                    else optional.add(named);
                }
            }
            Parser args = p.eps();
            for (int i = 0; i < required.size(); i++) {
                if (i > 0) args = args.plus(p.space());
                args = args.plus(required.get(i));
            }
            if (!optional.isEmpty()) {
                Parser anyOptional = p.choice();
                for (Parser opt : optional) anyOptional = anyOptional.or(opt);
                args = args.plus(p.repeat(p.space().plus(anyOptional), 0, -1));
            }
            if (!argsStart.isEmpty()) args = p.literal(argsStart).plus(args);
            if (!argsEnd.isEmpty()) args = args.plus(p.literal(argsEnd));
            Parser callIdSection = p.eps();
            boolean haveCallId = false;
            if (callIdPos == CallIdPosition.BETWEEN_FUNC_AND_ARGS && !callIdPrefix.isEmpty() && (!callIdSuffix.isEmpty() || !argsStart.isEmpty())) {
                haveCallId = true;
                if (!callIdSuffix.isEmpty()) {
                    callIdSection = p.optional(p.literal(callIdPrefix).plus(p.toolId(p.until(callIdSuffix))).plus(callIdSuffix));
                } else {
                    callIdSection = p.optional(p.literal(callIdPrefix).plus(p.toolId(p.until(argsStart))));
                }
            }
            Parser atomicPeek = !argNamePrefix.isEmpty() && !required.isEmpty() ? p.peek(p.literal(argNamePrefix)) : null;
            Parser f = funcParser(p, name, callIdSection, haveCallId, args, atomicPeek);
            choice[0] = choice[0].or(p.rule("tool-" + index, f));
        });
        Parser toolChoice = choice[0];
        Parser toolCalls;
        if (!perCallStart.isEmpty()) {
            Parser wrapped = p.literal(perCallStart).plus(p.space()).plus(toolChoice).plus(p.space()).plus(perCallEnd);
            if (inputs.parallelToolCalls()) {
                toolCalls = p.triggerRule("tool-call", wrapped.plus(p.zeroOrMore(p.space().plus(wrapped))).plus(p.space()));
            } else {
                toolCalls = p.triggerRule("tool-call", wrapped.plus(p.space()));
            }
            if (!sectionStart.isEmpty()) {
                toolCalls = p.triggerRule("tool-calls", p.literal(sectionStart).plus(p.space()).plus(toolCalls).plus(p.space())
                        .plus(sectionEnd.isEmpty() ? p.end() : p.literal(sectionEnd).plus(p.space())));
            }
        } else {
            String separator = ", ";
            if (inputs.parallelToolCalls()) {
                toolCalls = p.triggerRule("tool-call", p.literal(sectionStart).plus(p.space()).plus(toolChoice)
                        .plus(p.zeroOrMore(p.literal(separator).plus(toolChoice))).plus(p.space()).plus(sectionEnd));
            } else {
                toolCalls = p.triggerRule("tool-call", p.literal(sectionStart).plus(p.space()).plus(toolChoice).plus(p.space()).plus(sectionEnd));
            }
        }
        if (!inputs.toolChoice().isRequired()) toolCalls = p.optional(toolCalls);
        String trigger = !sectionStart.isEmpty() ? sectionStart : perCallStart;
        Parser before = trigger.isEmpty() ? p.eps() : p.until(trigger);
        return ctx.reasoningParser.plus(p.optional(p.content(before))).plus(toolCalls).plus(p.end());
    }
    
    /** The grammar trigger llama.cpp uses for JSON tool calls with no marker, or empty */
    String triggerPattern() {
        boolean topLevelName = (functionField.isEmpty() || functionField.equals("function")) && !nameField.contains(".");
        String marker = !sectionStart.isEmpty() ? sectionStart : perCallStart;
        if (marker.isEmpty() && toolMode == ToolFormat.JSON_NATIVE && !funNameIsKey && !toolsArrayWrapped && topLevelName) {
            return "\\{\\s*\"" + regexEscape(nameField) + "\"\\s*:";
        }
        return "";
    }
    
    /** common.cpp's regex_escape */
    static String regexEscape(String s) {
        StringBuilder out = new StringBuilder();
        for (char c : s.toCharArray()) {
            if (".^$|()*+?[]{}\\".indexOf(c) >= 0) out.append('\\');
            out.append(c);
        }
        return out.toString();
    }
}
