package ffm.llama.chat;

import ffm.llama.chat.peg.ChatPegMapper;
import ffm.llama.chat.peg.ParseContext;
import ffm.llama.chat.peg.ParseResult;
import ffm.llama.chat.peg.PegArena;
import ffm.llama.jinja.Template;
import ffm.llama.model.LlamaModel;
import ffm.llama.sampling.LlamaSampler;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * A rendered chat prompt, with what llama.cpp works out from the template to read the model's answer: a parser for
 * its reasoning, content and tool calls, and a grammar that keeps tool calls well formed.
 * <p>
 * The prompt knows which text came from the messages, so that a special token a user typed stays plain text when
 * the prompt is tokenized.
 */
public final class ChatPrompt {
    
    private final List<Template.Part> parts;
    private final String generationPrompt;
    private final PegArena parser;
    private final String grammar;
    private final boolean grammarLazy;
    private final List<GrammarTrigger> grammarTriggers;
    private final List<String> preservedTokens;
    private final List<String> additionalStops;
    private final String thinkingStartTag;
    private final List<String> thinkingEndTags;
    private final boolean supportsThinking;
    /** Makes the mapper that turns the parse into a message */
    private final Supplier<ChatPegMapper> mapper;
    
    ChatPrompt(List<Template.Part> parts, String generationPrompt, PegArena parser, String grammar, boolean grammarLazy,
               List<GrammarTrigger> grammarTriggers, List<String> preservedTokens, List<String> additionalStops,
               String thinkingStartTag, List<String> thinkingEndTags) {
        this(parts, generationPrompt, parser, grammar, grammarLazy, grammarTriggers, preservedTokens, additionalStops, thinkingStartTag,
                thinkingEndTags, (thinkingStartTag != null && !thinkingStartTag.isEmpty()) || !thinkingEndTags.isEmpty(), ChatPegMapper::new);
    }
    
    ChatPrompt(List<Template.Part> parts, String generationPrompt, PegArena parser, String grammar, boolean grammarLazy,
               List<GrammarTrigger> grammarTriggers, List<String> preservedTokens, List<String> additionalStops,
               String thinkingStartTag, List<String> thinkingEndTags, boolean supportsThinking, Supplier<ChatPegMapper> mapper) {
        this.supportsThinking = supportsThinking;
        this.mapper = mapper;
        this.parts = List.copyOf(parts);
        this.generationPrompt = generationPrompt;
        this.parser = parser;
        this.grammar = grammar == null ? "" : grammar;
        this.grammarLazy = grammarLazy;
        this.grammarTriggers = List.copyOf(grammarTriggers);
        this.preservedTokens = List.copyOf(preservedTokens);
        this.additionalStops = List.copyOf(additionalStops);
        this.thinkingStartTag = thinkingStartTag == null ? "" : thinkingStartTag;
        this.thinkingEndTags = List.copyOf(thinkingEndTags);
    }
    
    /** A prompt whose answer is all content */
    public ChatPrompt(List<Template.Part> parts, String generationPrompt) {
        this(parts, generationPrompt, null, "", false, List.of(), List.of(), List.of(), "", List.of());
    }
    
    ChatPrompt withParts(List<Template.Part> newParts) {
        return new ChatPrompt(newParts, generationPrompt, parser, grammar, grammarLazy, grammarTriggers, preservedTokens, additionalStops,
                thinkingStartTag, thinkingEndTags, supportsThinking, mapper);
    }
    
    /** The prompt's text, in pieces */
    public List<Template.Part> parts() {
        return parts;
    }
    
    /** The text that starts the model's answer, which the template adds at the end */
    public String generationPrompt() {
        return generationPrompt;
    }
    
    /** The grammar for the answer in GBNF, or an empty string when the answer is free */
    public String grammar() {
        return grammar;
    }
    
    /** Whether the grammar applies only from a trigger on */
    public boolean grammarLazy() {
        return grammarLazy;
    }
    
    /** Where a lazy grammar starts */
    public List<GrammarTrigger> grammarTriggers() {
        return grammarTriggers;
    }
    
    /** Texts that the sampler should keep as whole tokens, such as tool call markers */
    public List<String> preservedTokens() {
        return preservedTokens;
    }
    
    /** More texts that end the answer */
    public List<String> additionalStops() {
        return additionalStops;
    }
    
    /**
     * The grammar for a sampler, as llama.cpp's sampler sets it up: a trigger word that is one token of the model's
     * becomes a trigger token, and a grammar without triggers first reads the generation prompt
     *
     * @param model the model whose tokens the triggers are
     * @return the grammar, or null when the answer is free
     */
    public LlamaSampler.LlamaGrammar samplerGrammar(LlamaModel model) {
        if (grammar.isEmpty()) return null;
        List<String> words = new ArrayList<>();
        List<Integer> tokens = new ArrayList<>();
        List<String> patterns = new ArrayList<>();
        if (grammarLazy) {
            for (GrammarTrigger t : grammarTriggers) {
                switch (t.type()) {
                    case WORD -> {
                        int[] ids = model.tokenize(t.value(), false, true);
                        if (ids.length == 1) tokens.add(ids[0]);
                        else words.add(t.value());
                    }
                    case PATTERN -> patterns.add(t.value());
                    case PATTERN_FULL -> {
                        String v = t.value();
                        patterns.add(v.isEmpty() ? "^$" : (v.startsWith("^") ? "" : "^") + v + (v.endsWith("$") ? "" : "$"));
                    }
                    case TOKEN -> tokens.add(t.token());
                }
            }
            if (words.isEmpty() && tokens.isEmpty() && patterns.isEmpty()) throw new IllegalStateException("A lazy grammar needs a trigger");
        }
        return new LlamaSampler.LlamaGrammar(grammar, "root", words, tokens, patterns, grammarLazy ? "" : generationPrompt);
    }
    
    /** Whether the template's model can reason before its answer */
    public boolean supportsThinking() {
        return supportsThinking;
    }
    
    /** The tag that starts reasoning, or an empty string */
    public String thinkingStartTag() {
        return thinkingStartTag;
    }
    
    /** The tags that end reasoning */
    public List<String> thinkingEndTags() {
        return thinkingEndTags;
    }
    
    /** The whole prompt */
    public String text() {
        StringBuilder out = new StringBuilder();
        for (Template.Part part : parts) out.append(part.text());
        return out.toString();
    }
    
    /**
     * Tokenize the prompt. The template's own text may hold special tokens, and the messages' text is tokenized as plain text.
     * The model's start token is not added: the template writes it when the model needs it.
     */
    public int[] tokenize(LlamaModel model) {
        List<int[]> pieces = new ArrayList<>();
        int size = 0;
        for (Template.Part part : parts) {
            int[] tokens = model.tokenize(part.text(), false, !part.fromInput() || part.media());
            pieces.add(tokens);
            size += tokens.length;
        }
        int[] out = new int[size];
        int at = 0;
        for (int[] piece : pieces) {
            System.arraycopy(piece, 0, out, at, piece.length);
            at += piece.length;
        }
        return out;
    }
    
    /**
     * Read the model's answer, as llama.cpp's {@code common_chat_parse}
     *
     * @param output  what the model has written so far, without the generation prompt
     * @param partial whether the model may write more. A partial answer gives what is complete so far
     * @return the answer as an assistant message, with its reasoning and tool calls apart
     * @throws IllegalArgumentException if a complete answer does not have the template's format
     */
    public Message parse(String output, boolean partial) {
        PegArena arena = parser != null ? parser : ContentOnly.PARSER;
        int flags = ParseContext.LENIENT | (partial ? 0 : ParseContext.COMPLETE);
        ParseContext ctx = new ParseContext(generationPrompt + output, flags);
        ParseResult result = arena.parse(ctx);
        if (result.fail() && !(partial && result.end() > 0)) {
            throw new IllegalArgumentException("The model produced output that does not match the expected format");
        }
        ChatPegMapper mapper = this.mapper.get();
        mapper.fromAst(ctx.ast(), result);
        List<ToolCall> calls = new ArrayList<>();
        for (ChatPegMapper.ToolCallBuilder call : mapper.toolCalls) calls.add(new ToolCall(call.id, call.name, call.arguments));
        return new Message("assistant", mapper.content.toString(), null, mapper.reasoningContent.toString(), calls, null, null);
    }
    
    private static final class ContentOnly {
        static final PegArena PARSER = ffm.llama.chat.peg.ChatPegBuilder.build(ffm.llama.chat.peg.PegTokens.NONE,
                p -> p.content(p.rest()).plus(p.end()));
    }
    
    @Override
    public String toString() {
        return text();
    }
}
