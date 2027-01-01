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
    
    private ChatRequest(Builder b) {
        this.messages = List.copyOf(b.messages);
        this.tools = List.copyOf(b.tools);
        this.addGenerationPrompt = b.addGenerationPrompt;
        this.enableThinking = b.enableThinking;
        this.reasoningEffort = b.reasoningEffort;
        this.preserveReasoning = b.preserveReasoning;
        this.templateArguments = java.util.Collections.unmodifiableMap(new LinkedHashMap<>(b.templateArguments));
        this.now = b.now;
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
    
    public static final class Builder {
        private final List<Message> messages = new ArrayList<>();
        private final List<ChatTool> tools = new ArrayList<>();
        private boolean addGenerationPrompt = true;
        private boolean enableThinking = true;
        private String reasoningEffort;
        private Boolean preserveReasoning;
        private final Map<String, Object> templateArguments = new LinkedHashMap<>();
        private ZonedDateTime now;
        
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
        
        public ChatRequest build() {
            return new ChatRequest(this);
        }
    }
}
