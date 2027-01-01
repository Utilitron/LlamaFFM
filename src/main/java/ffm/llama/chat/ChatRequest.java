package ffm.llama.chat;

import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * What to render with a chat template: the messages, the tools and the template's options.
 */
public final class ChatRequest {
    
    private final List<Message> messages;
    private final List<ChatTool> tools;
    private final boolean addGenerationPrompt;
    private final boolean enableThinking;
    private final String reasoningEffort;
    private final Boolean preserveReasoning;
    private final Map<String, Object> templateArguments;
    private final ZonedDateTime now;
    private final ToolChoice toolChoice;
    private final boolean parallelToolCalls;
    private final String jsonSchema;
    private final boolean extractReasoning;
    private final Continuation continuation;
    private final boolean promptHints;
    
    /** How the model goes on with the last message, as llama.cpp's {@code continue_final_message} */
    public enum Continuation {
        /** The last message is done, and the model writes a new one */
        NONE,
        /** Go on with the last message's content, or with its reasoning when it has only reasoning */
        AUTO,
        /** Go on with the last message's reasoning */
        REASONING,
        /** Go on with the last message's content */
        CONTENT
    }
    
    private ChatRequest(Builder b) {
        this.messages = List.copyOf(b.messages);
        this.tools = List.copyOf(b.tools);
        this.addGenerationPrompt = b.addGenerationPrompt;
        this.enableThinking = b.enableThinking;
        this.reasoningEffort = b.reasoningEffort;
        this.preserveReasoning = b.preserveReasoning;
        this.templateArguments = java.util.Collections.unmodifiableMap(new LinkedHashMap<>(b.templateArguments));
        this.now = b.now;
        this.toolChoice = b.toolChoice;
        this.parallelToolCalls = b.parallelToolCalls;
        this.jsonSchema = b.jsonSchema;
        this.extractReasoning = b.extractReasoning;
        this.continuation = b.continuation;
        this.promptHints = b.promptHints;
    }
    
    public static Builder builder() {
        return new Builder();
    }
    
    /** A request for the model's answer to these messages */
    public static ChatRequest of(List<Message> messages) {
        return builder().messages(messages).build();
    }
    
    public List<Message> getMessages() { return messages; }
    
    public List<ChatTool> getTools() { return tools; }
    
    public boolean isAddGenerationPrompt() { return addGenerationPrompt; }
    
    public boolean isEnableThinking() { return enableThinking; }
    
    /** The reasoning effort, or null */
    public String getReasoningEffort() { return reasoningEffort; }
    
    /** Whether to keep reasoning in earlier messages, or null to leave it to the template */
    public Boolean getPreserveReasoning() { return preserveReasoning; }
    
    public Map<String, Object> getTemplateArguments() { return templateArguments; }
    
    /** The time the template sees, or null for now */
    public ZonedDateTime getNow() { return now; }
    
    public ToolChoice getToolChoice() { return toolChoice; }
    
    public boolean isParallelToolCalls() { return parallelToolCalls; }
    
    /** The JSON schema the answer must match, or null */
    public String getJsonSchema() { return jsonSchema; }
    
    public boolean isExtractReasoning() { return extractReasoning; }
    
    public Continuation getContinuation() { return continuation; }
    
    public boolean isPromptHints() { return promptHints; }
    
    public static final class Builder {
        private final List<Message> messages = new ArrayList<>();
        private final List<ChatTool> tools = new ArrayList<>();
        private boolean addGenerationPrompt = true;
        private boolean enableThinking = true;
        private String reasoningEffort;
        private Boolean preserveReasoning;
        private final Map<String, Object> templateArguments = new LinkedHashMap<>();
        private ZonedDateTime now;
        private ToolChoice toolChoice = ToolChoice.AUTO;
        private boolean parallelToolCalls;
        private String jsonSchema;
        private boolean extractReasoning = true;
        private Continuation continuation = Continuation.NONE;
        private boolean promptHints = true;
        
        public Builder messages(List<Message> messages) {
            this.messages.clear();
            this.messages.addAll(messages);
            return this;
        }
        
        public Builder message(Message message) {
            messages.add(Objects.requireNonNull(message));
            return this;
        }
        
        public Builder tools(List<ChatTool> tools) {
            this.tools.clear();
            this.tools.addAll(tools);
            return this;
        }
        
        public Builder tool(ChatTool tool) {
            tools.add(Objects.requireNonNull(tool));
            return this;
        }
        
        /** Whether to end the prompt with the start of the model's answer. On by default */
        public Builder addGenerationPrompt(boolean value) {
            this.addGenerationPrompt = value;
            return this;
        }
        
        /** Whether the model may think before it answers, for templates that read {@code enable_thinking}. On by default */
        public Builder enableThinking(boolean value) {
            this.enableThinking = value;
            return this;
        }
        
        /** How hard the model should think, such as {@code low} or {@code high}, for templates that read it */
        public Builder reasoningEffort(String value) {
            this.reasoningEffort = value;
            return this;
        }
        
        /** Whether earlier messages keep their reasoning, for templates that can drop it */
        public Builder preserveReasoning(Boolean value) {
            this.preserveReasoning = value;
            return this;
        }
        
        /**
         * Set another variable that the template reads, as llama.cpp's {@code chat_template_kwargs} do
         *
         * @param name the variable
         * @param value maps, lists, strings, numbers, booleans and nulls, or values from {@link ffm.llama.json.Json}
         */
        public Builder templateArgument(String name, Object value) {
            templateArguments.put(Objects.requireNonNull(name), value);
            return this;
        }
        
        /** The time that the template sees in its date and {@code strftime_now} */
        public Builder now(ZonedDateTime now) {
            this.now = now;
            return this;
        }
        
        /** Whether the model may, must or must not call the tools, and which. {@link ToolChoice#AUTO} by default */
        public Builder toolChoice(ToolChoice value) {
            this.toolChoice = Objects.requireNonNull(value);
            return this;
        }
        
        /** Whether the model may call several tools in one answer. Off by default, as in llama.cpp */
        public Builder parallelToolCalls(boolean value) {
            this.parallelToolCalls = value;
            return this;
        }
        
        /** A JSON schema that the answer must match, or null for none */
        public Builder jsonSchema(String value) {
            this.jsonSchema = value == null || value.isEmpty() ? null : value;
            return this;
        }
        
        /**
         * Whether the parser puts the model's reasoning apart from its answer. On by default, as in llama-server.
         * Off, the reasoning stays in the content
         */
        public Builder extractReasoning(boolean value) {
            this.extractReasoning = value;
            return this;
        }
        
        /** Whether the model goes on with the last message instead of writing a new one. {@link Continuation#NONE} by default */
        public Builder continuation(Continuation value) {
            this.continuation = Objects.requireNonNull(value);
            return this;
        }
        
        /**
         * Whether a tool choice other than {@link ToolChoice#AUTO} is also told to the model, at the end of the last user
         * message. On by default, as in llama.cpp
         */
        public Builder promptHints(boolean value) {
            this.promptHints = value;
            return this;
        }
        
        public ChatRequest build() {
            return new ChatRequest(this);
        }
    }
}
