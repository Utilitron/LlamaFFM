package ffm.llama.service;

import ffm.llama.binding.LlamaBindings;
import ffm.llama.chat.ChatPrompt;
import ffm.llama.chat.ChatRequest;
import ffm.llama.chat.ChatTemplate;
import ffm.llama.chat.Message;
import ffm.llama.jinja.Template;
import ffm.llama.config.ModelConfig;
import ffm.llama.enums.PoolingType;
import ffm.llama.exception.LlmServiceTimeoutException;
import ffm.llama.message.*;
import ffm.llama.batch.LlamaBatch;
import ffm.llama.context.LlamaContext;
import ffm.llama.model.LlamaModel;
import ffm.llama.context.state.CachedContextState;
import ffm.llama.context.state.ContextStateManager;
import ffm.llama.sampling.LlamaSampler;
import ffm.llama.session.GenerationResult;
import ffm.llama.session.GenerationSession;
import ffm.llama.session.PromptCache;
import ffm.llama.session.strategy.ContextStrategy;
import ffm.llama.utils.LlmToolGrammar;
import ffm.llama.utils.NativeCalls;
import ffm.llama.utils.NativeMemoryUtils;
import ffm.llama.utils.TemplateDetector;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Predicate;
import java.util.function.UnaryOperator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * High-level LLM service
 */
public class LlmService implements AutoCloseable {
    
    // Initialize llama.cpp backend once
    static {
        LlamaBindings.init();
    }
    
    // Model registry - maps model names to context pools
    private final ConcurrentHashMap<String, ModelContextPool> loadedModels = new ConcurrentHashMap<>();
    
    // Evicted state cache - stores KV cache snapshots in RAM
    private final ConcurrentHashMap<String, CachedContextState> evictedStates = new ConcurrentHashMap<>();
    
    private final ReentrantReadWriteLock serviceLock = new ReentrantReadWriteLock();
    private volatile int defaultPoolSize = 4;
    private volatile long contextBorrowTimeoutMs = 30_000;
    
    private volatile boolean promptReuse = true;
    private volatile boolean verbose = false;
    
    /**
     * Set the default pool size for newly loaded models.
     * Does not affect already loaded models.
     *
     * @param size Number of contexts to create per model (minimum 1)
     */
    public void setDefaultPoolSize(int size) {
        if (size < 1) throw new IllegalArgumentException("Pool size must be at least 1");
        this.defaultPoolSize = size;
    }
    
    /**
     * Set the timeout for borrowing a context from a model pool.
     *
     * @param timeoutMs Timeout in milliseconds (0 = wait indefinitely)
     */
    public void setContextBorrowTimeout(long timeoutMs) {
        if (timeoutMs < 0) throw new IllegalArgumentException("Timeout must be non‑negative");
        this.contextBorrowTimeoutMs = timeoutMs;
    }
    
    /**
     * Whether a prompt only reads what its context does not already hold, which makes the next turn of a long chat start
     * much faster. On by default. Off, each call reads its whole prompt, and its answer does not depend on earlier
     * calls even in rounding differences.
     */
    public void setPromptReuse(boolean promptReuse) {
        this.promptReuse = promptReuse;
    }
    
    /**
     * Load a model with default configuration
     *
     * @param modelPath Path to .gguf model file
     * @return Model identifier for subsequent calls
     */
    public String loadModel(String modelPath) {
        return loadModel(modelPath, null);
    }
    
    /**
     * Load a model with explicit model configuration and default pool size
     *
     * @param modelPath   Path to .gguf model file
     * @param modelConfig Model configuration (null = default settings)
     * @return Model identifier for subsequent calls
     */
    public String loadModel(String modelPath, ModelConfig modelConfig) {
        return loadModel(modelPath, modelConfig, defaultPoolSize);
    }
    
    /**
     * Load a model with explicit model configuration and pool size.
     * Attempts to restore KV cache from evicted state if available and compatible.
     * <p>
     * Thread safety: acquires the service write lock; concurrent calls are
     * serialised.  Inference on other models may still proceed.
     *
     * @param modelPath   Path to .gguf model file
     * @param modelConfig Model configuration (null = default settings)
     * @param poolSize    Number of concurrent contexts (minimum 1)
     * @return Model identifier for subsequent calls
     */
    public String loadModel(String modelPath, ModelConfig modelConfig, int poolSize) {
        if (poolSize < 1)
            throw new IllegalArgumentException("Pool size must be at least 1");
        
        String modelName = Paths.get(modelPath).getFileName().toString();
        
        lockForChange();
        try {
            // Check if already loaded
            if (loadedModels.containsKey(modelName)) {
                // Models are identified by file name, so never answer for a different file
                String loadedPath = loadedModels.get(modelName).model.getPath();
                if (!isSameFile(loadedPath, modelPath)) {
                    throw new IllegalStateException("A different model with this file name is already loaded: " + loadedPath);
                }
                if (verbose) System.out.println("Model already loaded: " + modelName);
                return modelName;
            }
            
            // Load model
            LlamaModel model = new LlamaModel(modelPath, modelConfig);
            
            // Without a configuration, the model chose the documented defaults
            ModelConfig finalConfig = model.getModelConfig();
            
            // Create context pool and register immediately
            ModelContextPool pool;
            try {
                pool = new ModelContextPool(model, finalConfig, poolSize);
            } catch (RuntimeException e) {
                model.close();
                throw e;
            }
            loadedModels.put(modelName, pool);
            
            // Obtain first context for state restore / info (safe – pool is pre‑filled)
            LlamaContext firstCtx = pool.firstAvailable();
            
            // Check for cached state and restore if compatible
            CachedContextState cachedState = evictedStates.get(modelPath);
            boolean restored = false;
            
            if (cachedState != null && firstCtx != null) {
                if (cachedState.isCompatibleWith(modelPath, finalConfig)) {
                    // Attempt to restore cached KV cache
                    restored = ContextStateManager.restoreContext(firstCtx, cachedState);
                    
                    if (restored) {
                        System.out.printf("Restored KV cache for %s (%.2f MB, saved %d ms ago)%n",
                                modelName, cachedState.getSizeMB(), cachedState.getAgeMs());
                        
                        // Remove from cache after successful restore
                        evictedStates.remove(modelPath);
                    } else {
                        System.err.println("Failed to restore cached state for " + modelName);
                        // Discard incompatible/corrupted state
                        evictedStates.remove(modelPath);
                    }
                } else {
                    if (verbose) System.out.println(
                            "Cached state for " + modelName + " is incompatible with current config, discarding");
                    evictedStates.remove(modelPath);
                }
            }
            
            System.out.println("Loaded model: " + modelName);
            if (verbose) {
                System.out.println("Loaded model: " + modelName + (restored ? " [KV cache restored]" : ""));
                model.printInfo();
                if (firstCtx != null) {
                    firstCtx.printInfo();
                }
            }
            
            return modelName;
            
        } catch (Exception e) {
            throw new RuntimeException("Failed to load model: " + modelName, e);
        } finally {
            serviceLock.writeLock().unlock();
        }
    }
    
    /**
     * Take the write lock. A generation callback already holds the read lock, so waiting there would never end.
     */
    private void lockForChange() {
        if (serviceLock.getReadHoldCount() > 0) {
            throw new IllegalStateException("Models cannot be loaded, unloaded or closed from a generation callback");
        }
        serviceLock.writeLock().lock();
    }
    
    private static boolean isSameFile(String first, String second) {
        try {
            return Files.isSameFile(Paths.get(first), Paths.get(second));
        } catch (IOException e) {
            return false;
        }
    }
    
    /**
     * Unload a model and free its resources.
     * Does NOT snapshot state (use evictLRU for that).
     *
     * @param modelPath Path to the model to unload
     */
    public void unloadModel(String modelPath) {
        String modelName = Paths.get(modelPath).getFileName().toString();
        
        lockForChange();
        try {
            ModelContextPool pool = loadedModels.remove(modelName);
            if (pool != null) {
                // Wait for all contexts to be returned
                while (pool.getAvailableCount() < pool.getPoolSize()) {
                    try { Thread.sleep(100); } catch (InterruptedException e) {
                        Thread.currentThread().interrupt(); break;
                    }
                }
                pool.close();
                pool.model.close();
                System.out.println("Unloaded model: " + modelName);
            }
        } finally {
            serviceLock.writeLock().unlock();
        }
    }
    
    /**
     * Apply a chat template (Jinja2) to a list of messages.
     * If a template string is provided, it is used; otherwise the model's default template is used.
     * If any message is an instance of LlmMessageWithTools, its tool definitions are injected
     * into the system message (or a new system message is created) before applying the template.
     *
     * @param template     The Jinja2 template string (may be null to use the model's default)
     * @param history      The list of messages
     * @param addAssistant Whether to add an assistant generation prompt at the end
     * @return The formatted prompt string
     */
    public String applyChatTemplate(String template, List<? extends LlmMessage> history, boolean addAssistant) {
        return applyChatTemplate(template, history, addAssistant, UnaryOperator.identity());
    }
    
    /**
     * @param guard Applied to the text of user and tool messages, which the application may not control
     */
    private String applyChatTemplate(String template, List<? extends LlmMessage> history, boolean addAssistant, UnaryOperator<String> guard) {
        try (Arena arena = Arena.ofConfined()) {
            String toolDefinitions = null;
            List<LlmMessage> bakedHistory = new ArrayList<>();
            
            // Extract tool definitions from any LlmMessageWithTools and collect plain messages
            for (LlmMessage msg : history) {
                if (msg instanceof LlmMessageWithTools toolMsg) {
                    if (toolDefinitions == null) {
                        toolDefinitions = LlmToolGrammar.injectTools(TemplateDetector.detectTemplate(template), toolMsg.toolDefinitions());
                    }
                    String content = msg.role() == MessageRole.USER ? guard.apply(msg.content()) : msg.content();
                    bakedHistory.add(new ChatMessage(msg.role(), content));
                } else if (msg instanceof ToolMessage toolMsg) {
                    bakedHistory.add(new ToolMessage(toolMsg.role(), toolMsg.toolCallId(), toolMsg.toolName(), guard.apply(toolMsg.content())));
                } else if (msg.role() == MessageRole.USER || msg.role() == MessageRole.TOOL) {
                    bakedHistory.add(new ChatMessage(msg.role(), guard.apply(msg.content())));
                } else {
                    bakedHistory.add(msg);
                }
            }
            
            // Inject tool definitions into the system message (or create one)
            if (toolDefinitions != null && !toolDefinitions.isEmpty()) {
                boolean injected = false;
                
                for (int i = 0; i < bakedHistory.size(); i++) {
                    LlmMessage msg = bakedHistory.get(i);
                    
                    if (msg.role() == MessageRole.SYSTEM) {
                        bakedHistory.set(i, new ChatMessage(MessageRole.SYSTEM, msg.content() + " " + toolDefinitions));
                        injected = true;
                        break;
                    }
                }
                
                if (!injected) bakedHistory.addFirst(new ChatMessage(MessageRole.SYSTEM, toolDefinitions));
            }
            
            // Without a template, llama.cpp uses ChatML
            TemplateDetector.LlmChatTemplate detected = template == null
                    ? TemplateDetector.LlmChatTemplate.CHATML : TemplateDetector.detectTemplate(template);
            boolean foldToolResults = LlmToolGrammar.needsToolResultFolding(detected);
            boolean endsWithToolResult = !bakedHistory.isEmpty() && bakedHistory.getLast().role() == MessageRole.TOOL;
            if (foldToolResults) bakedHistory = LlmToolGrammar.foldToolResults(bakedHistory);
            if (LlmToolGrammar.needsToolResultsFromUser(detected)) bakedHistory = LlmToolGrammar.toolResultsFromUser(detected, bakedHistory);
            
            bakedHistory = LlmToolGrammar.withoutOldThinking(bakedHistory);
            
            int nativeCount = bakedHistory.size();
            MemorySegment chatArray = arena.allocate(LlamaBindings.CHAT_LAYOUT, nativeCount);
            
            // Allocate it as a C-string. If null, we fall back to NULL for the internal default.
            MemorySegment templateSeg = (template != null) ? arena.allocateFrom(template) : MemorySegment.NULL;
            
            for (int i = 0; i < nativeCount; i++) {
                LlmMessage msg = bakedHistory.get(i);
                MemorySegment currentStruct = chatArray.asSlice(i * LlamaBindings.CHAT_LAYOUT.byteSize());
                
                currentStruct.set(ValueLayout.ADDRESS, 0, arena.allocateFrom(LlmToolGrammar.roleName(detected, msg.role())));
                currentStruct.set(ValueLayout.ADDRESS, 8, // A C string ends at the first NUL, which would drop the rest of the message
                        arena.allocateFrom(msg.content().replace("\0", "")));
            }
            
            // First Pass: Get the required buffer size
            int requiredSize = (int) LlamaBindings.llama_chat_apply_template.invokeExact(templateSeg, chatArray, (long) nativeCount, addAssistant, MemorySegment.NULL, 0);
            if (requiredSize < 0)
                throw new RuntimeException("llama.cpp's built-in templates do not support this model's chat template (error code " + requiredSize + ")");
            
            // Second Pass: Allocate the buffer and fill it
            MemorySegment buffer = arena.allocate(ValueLayout.JAVA_BYTE, requiredSize);
            
            int actualSize = (int) LlamaBindings.llama_chat_apply_template.invokeExact(templateSeg, chatArray, (long) nativeCount, addAssistant, buffer, requiredSize);
            if (actualSize <= 0) throw new RuntimeException("Template application failed during formatting.");
            
            String prompt = NativeMemoryUtils.readCStringExact(buffer, actualSize);
            
            // The model answers right after a tool result, so do not end its turn there
            if (foldToolResults && endsWithToolResult && prompt.endsWith(LlmToolGrammar.MISTRAL_EOS)) {
                prompt = prompt.substring(0, prompt.length() - LlmToolGrammar.MISTRAL_EOS.length());
            }
            return prompt;
        } catch (Throwable e) {
            throw NativeCalls.failure("Failed to apply chat template", e);
        }
    }
    
    /**
     * Generate text with greedy sampling
     *
     * @param modelName    Model identifier
     * @param conversation The structured chat history (System, User, Assistant roles)
     * @return Generated text
     */
    public String generate(String modelName, List<? extends LlmMessage> conversation) {
        return generate(modelName, conversation, LlamaSampler.SamplerConfig.greedy());
    }
    
    /**
     * Generate text with custom sampling configuration
     *
     * @param modelName     Model identifier
     * @param conversation  The structured chat history (System, User, Assistant roles)
     * @param samplerConfig Sampling strategy
     * @return Generated text
     */
    public String generate(String modelName, List<? extends LlmMessage> conversation, LlamaSampler.SamplerConfig samplerConfig) {
        StringBuilder result = new StringBuilder();
        generateStreaming(modelName, conversation, samplerConfig, result::append);
        return result.toString();
    }
    
    /**
     * Generate text with streaming callback
     * Calls the callback for each generated token
     *
     * @param modelName     Model identifier
     * @param conversation  The structured chat history (System, User, Assistant roles)
     * @param samplerConfig Sampling strategy
     * @param callback      Function called with each generated token
     */
    public void generateStreaming(
            String modelName,
            List<? extends LlmMessage> conversation,
            LlamaSampler.SamplerConfig samplerConfig,
            Consumer<String> callback
    ) {
        generateStreaming(modelName, conversation, samplerConfig, 0, text -> {
            callback.accept(text);
            return true;
        });
    }
    
    /**
     * Generate text with a streaming callback that can end the reply, and a token limit
     *
     * @param modelName     Model identifier
     * @param conversation  The structured chat history (System, User, Assistant roles)
     * @param samplerConfig Sampling strategy
     * @param maxTokens     Maximum tokens to generate (0 = unlimited, until the model ends its reply)
     * @param callback      Function called with each generated token. Returns false to stop after this token.
     * @return The token counts and the reason the reply ended
     */
    public GenerationResult generateStreaming(
            String modelName,
            List<? extends LlmMessage> conversation,
            LlamaSampler.SamplerConfig samplerConfig,
            int maxTokens,
            Predicate<String> callback
    ) {
        if (maxTokens < 0) throw new IllegalArgumentException("Maximum tokens must not be negative");
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null)
                throw new IllegalArgumentException("Model not loaded: " + modelName);

            int[] promptTokens = promptTokens(pool.model, conversation);
            requireFits(promptTokens, pool.modelConfig);
            LlamaContext ctx = null;
            try {
                ctx = pool.borrowContext(contextBorrowTimeoutMs, promptTokens);
                return performGeneration(pool, ctx, promptTokens, samplerConfig, maxTokens, callback);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for context", e);
            } finally {
                if (ctx != null) pool.returnContext(ctx);
            }
        } finally {
            serviceLock.readLock().unlock();
        }
    }

    private int[] promptTokens(LlamaModel model, List<? extends LlmMessage> conversation) {
        // Encoder models such as T5 take plain text. They have no chat template, and ChatML would confuse them
        return model.hasEncoder() && model.getChatTemplate() == null
                ? model.tokenize(conversation.stream().map(LlmMessage::content).collect(Collectors.joining("\n")), true, false)
                : model.tokenizeGuarded(applyChatTemplate(
                        model.getChatTemplate(), conversation, true, model.controlTokenGuard()::protect));
    }
    
    /** Context overflow - prevents native crashes and undefined behavior */
    private static void requireFits(int[] promptTokens, ModelConfig config) {
        if (promptTokens.length > config.getContextSize()) {
            throw new IllegalStateException(String.format(
                    "Prompt exceeds context window: %d > %d", promptTokens.length, config.getContextSize()));
        }
    }
    
    private void readPrompt(GenerationSession session, int[] promptTokens) {
        if (promptReuse) {
            session.replacePrompt(promptTokens);
        } else {
            session.reset();
            session.prefill(promptTokens);
        }
    }

    private GenerationResult performGeneration(
            ModelContextPool pool,
            LlamaContext ctx,
            int[] promptTokens,
            LlamaSampler.SamplerConfig samplerConfig,
            int maxTokens,
            Predicate<String> callback
    ) {
        // Use GenerationSession for the prefill and generation loop
        try (GenerationSession session = GenerationSession.builder()
                .model(pool.model)
                .context(ctx)
                .promptCache(pool.promptCache(ctx))
                .sampler(samplerConfig)
                .contextStrategy(ContextStrategy.slidingWindow(pool.modelConfig.getContextSize()))
                .verbose(verbose)
                .build()) {
            
            readPrompt(session, promptTokens);
            GenerationResult result = session.generateWhile(callback, maxTokens);
            
            if (verbose) System.out.println(session.getMetrics().summary());
            return result;
        } catch (Exception e) {
            throw new RuntimeException("Generation failed for model: " + pool.model.getPath(), e);
        }
    }
    
    /**
     * Chat with the model's own template, as llama.cpp's server does: the request's tools and JSON schema become a grammar,
     * and the answer is read into content, reasoning and tool calls
     *
     * @param modelName Model identifier
     * @param request   The messages, tools and options
     * @return The answer
     */
    public ChatResult chat(String modelName, ChatRequest request) {
        return chat(modelName, request, LlamaSampler.SamplerConfig.greedy(), 0, delta -> true);
    }
    
    /**
     * Chat with the model's own template, streaming the answer
     *
     * @param modelName     Model identifier
     * @param request       The messages, tools and options
     * @param samplerConfig Sampling strategy. Its grammar, if it has one, is used instead of the template's
     * @param maxTokens     Maximum tokens to generate (0 = unlimited, until the model ends its reply)
     * @param callback      Called with the new content and reasoning as the model writes them, without the template's
     *                      markup. Tool calls come only in the result. Returns false to stop.
     * @return The answer, with the model's text and the token counts
     * @throws ffm.llama.jinja.TemplateException if the template fails, also when it refuses the messages
     */
    public ChatResult chat(String modelName, ChatRequest request, LlamaSampler.SamplerConfig samplerConfig, int maxTokens,
                           Predicate<ChatDelta> callback) {
        if (maxTokens < 0) throw new IllegalArgumentException("Maximum tokens must not be negative");
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null)
                throw new IllegalArgumentException("Model not loaded: " + modelName);
            ChatPrompt prompt = pool.chatTemplate().apply(request);
            for (Template.Part part : prompt.parts()) {
                if (part.media()) throw new IllegalArgumentException("LlmService does not take images or audio. Use a MultimodalProjector.");
            }
            int[] promptTokens = prompt.tokenize(pool.model);
            requireFits(promptTokens, pool.modelConfig);
            LlamaContext ctx = null;
            try {
                ctx = pool.borrowContext(contextBorrowTimeoutMs, promptTokens);
                return performChat(pool, ctx, prompt, promptTokens, samplerConfig, maxTokens, callback);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for context", e);
            } finally {
                if (ctx != null) pool.returnContext(ctx);
            }
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    private ChatResult performChat(ModelContextPool pool, LlamaContext ctx, ChatPrompt prompt, int[] promptTokens,
                                   LlamaSampler.SamplerConfig samplerConfig, int maxTokens, Predicate<ChatDelta> callback) {
        LlamaModel model = pool.model;
        LlamaSampler.LlamaGrammar grammar = samplerConfig.grammar != null ? null : prompt.samplerGrammar(model);
        ChatStream stream = new ChatStream(prompt, callback);
        try (GenerationSession session = GenerationSession.builder()
                .model(model)
                .context(ctx)
                .promptCache(pool.promptCache(ctx))
                .sampler(new LlamaSampler(samplerConfig, model.vocabPtr(), grammar))
                .contextStrategy(ContextStrategy.slidingWindow(pool.modelConfig.getContextSize()))
                .verbose(verbose)
                .build()) {
            readPrompt(session, promptTokens);
            GenerationResult result = session.generateWhile(stream::accept, maxTokens);
            if (stream.stopped) {
                result = new GenerationResult(result.promptTokens(), result.generatedTokens(), GenerationResult.FinishReason.END_OF_GENERATION, result.reusedTokens());
            }
            if (verbose) System.out.println(session.getMetrics().summary());
            Message message = withToolCallIds(stream.finish(result.finishReason() != GenerationResult.FinishReason.END_OF_GENERATION));
            return new ChatResult(message, stream.text.toString(), result);
        } catch (RuntimeException e) {
            throw new RuntimeException("Generation failed for model: " + model.getPath(), e);
        }
    }
    
    private static final String ID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    private static final java.security.SecureRandom ID_RANDOM = new java.security.SecureRandom();
    
    /** Gives each tool call that the model wrote without an id a random one, as llama.cpp's server does, so its result can be sent back */
    private static Message withToolCallIds(Message message) {
        if (message.toolCalls().stream().allMatch(call -> !call.id().isEmpty())) return message;
        List<ffm.llama.chat.ToolCall> calls = new ArrayList<>();
        for (ffm.llama.chat.ToolCall call : message.toolCalls()) {
            if (!call.id().isEmpty()) {
                calls.add(call);
                continue;
            }
            StringBuilder id = new StringBuilder(32);
            for (int i = 0; i < 32; i++) id.append(ID_CHARS.charAt(ID_RANDOM.nextInt(ID_CHARS.length())));
            calls.add(new ffm.llama.chat.ToolCall(id.toString(), call.name(), call.arguments()));
        }
        return new Message(message.role(), message.content(), message.contentParts(), message.reasoningContent(), calls,
                message.toolName(), message.toolCallId());
    }
    
    /** Reads the answer as it comes, as llama.cpp's server does: the template's stop words end it, and the text is parsed for the new content */
    private static final class ChatStream {
        final ChatPrompt prompt;
        final Predicate<ChatDelta> callback;
        final List<String> stops;
        final StringBuilder text = new StringBuilder();
        String content = "";
        String reasoning = "";
        boolean stopped;
        
        ChatStream(ChatPrompt prompt, Predicate<ChatDelta> callback) {
            this.prompt = prompt;
            this.callback = callback;
            this.stops = prompt.additionalStops().stream().filter(stop -> !stop.isEmpty()).toList();
        }
        
        boolean accept(String piece) {
            text.append(piece);
            for (String stop : stops) {
                int at = text.indexOf(stop);
                if (at >= 0) {
                    text.setLength(at);
                    stopped = true;
                }
            }
            if (stopped) return false;
            // Hold back the end of the text while it may be the start of a stop word
            int held = 0;
            for (String stop : stops) {
                for (int n = Math.min(stop.length() - 1, text.length()); n > held; n--) {
                    if (text.substring(text.length() - n).equals(stop.substring(0, n))) {
                        held = n;
                        break;
                    }
                }
            }
            Message partial;
            try {
                partial = prompt.parse(text.substring(0, text.length() - held), true);
            } catch (IllegalArgumentException e) {
                return true;
            }
            return emit(partial);
        }
        
        /** Sends what is new since the last call. Text that the parser reads another way later is not sent again */
        private boolean emit(Message message) {
            String newContent = message.content();
            String newReasoning = message.reasoningContent();
            String contentDelta = newContent.startsWith(content) ? newContent.substring(content.length()) : "";
            String reasoningDelta = newReasoning.startsWith(reasoning) ? newReasoning.substring(reasoning.length()) : "";
            if (contentDelta.isEmpty() && reasoningDelta.isEmpty()) return true;
            content += contentDelta;
            reasoning += reasoningDelta;
            return callback.test(new ChatDelta(contentDelta, reasoningDelta));
        }
        
        /** The whole answer. Output that does not have the template's format is content */
        Message finish(boolean cutOff) {
            String output = text.toString();
            Message message;
            try {
                message = prompt.parse(output, cutOff);
            } catch (IllegalArgumentException e) {
                try {
                    message = prompt.parse(output, true);
                } catch (IllegalArgumentException again) {
                    message = Message.assistant(output);
                }
            }
            emit(message);
            return message;
        }
    }
    
    /**
     * Count the tokens of a text, as {@link #embed} does
     *
     * @param modelName Model identifier
     * @param text      Text to count
     * @return Number of tokens, with the ones the model adds at the start and end
     */
    public int countTokens(String modelName, String text) {
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null)
                throw new IllegalArgumentException("Model not loaded: " + modelName);
            return pool.model.tokenize(text, true, false).length;
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    /**
     * Generate embeddings for text
     * Requires model loaded with embeddings=true in context params
     * Automatically detects pooling type and uses appropriate strategy
     *
     * @param modelName Model identifier (should be embedding model like nomic-embed)
     * @param text      Text to embed
     * @return Embedding vector as float array
     */
    public float[] embed(String modelName, String text) {
        return embed(modelName, text, false);
    }
    
    /**
     * Generate embeddings for text
     * Requires model loaded with embeddings=true in context params
     * Automatically detects pooling type and uses appropriate strategy
     *
     * @param modelName Model identifier (should be embedding model like nomic-embed)
     * @param text      Text to embed
     * @param truncate  If true, silently truncates to fit context; otherwise throws on overflow
     * @return Embedding vector as float array
     */
    public float[] embed(String modelName, String text, boolean truncate) {
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null)
                throw new IllegalArgumentException("Model not loaded: " + modelName);
            
            // Validate that model is configured for embeddings
            if (!pool.modelConfig.isEmbeddings())
                throw new IllegalStateException("Model not configured for embeddings.");

            LlamaContext ctx = null;
            try {
                ctx = pool.borrowContext(contextBorrowTimeoutMs);
                return performEmbedding(pool.model, ctx, pool.modelConfig, text, truncate);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for context", e);
            } finally {
                if (ctx != null) pool.returnContext(ctx);
            }
        } finally {
            serviceLock.readLock().unlock();
        }
    }

    /**
     * Sort documents by how well they answer a search query. Needs a reranking model, loaded with embeddings=true.
     * A query and one document together must fit into the batch size.
     *
     * @param documents Texts to compare
     * @return one result for each document, best first
     */
    public List<RerankResult> rerank(String modelName, String query, List<String> documents) {
        return withRankingModel(modelName, (model, ctx) -> {
            List<RerankResult> results = new ArrayList<>();
            for (int i = 0; i < documents.size(); i++) {
                results.add(new RerankResult(i, rankingScores(ctx, model.tokenizeRerank(query, documents.get(i)), 1)[0]));
            }
            results.sort(Comparator.comparingDouble(RerankResult::score).reversed());
            return results;
        });
    }
    
    /**
     * Score a text with a classification model, loaded with embeddings=true.
     *
     * @return the score of each label, in the order of the model. Whether they are probabilities depends on the model
     */
    public List<LabelScore> classify(String modelName, String text) {
        return withRankingModel(modelName, (model, ctx) -> {
            List<String> labels = model.getClassifierLabels();
            float[] scores = rankingScores(ctx, model.tokenize(text, true, false), labels.size());
            return IntStream.range(0, scores.length).mapToObj(i -> new LabelScore(labels.get(i), scores[i])).toList();
        });
    }
    
    private <T> T withRankingModel(String modelName, BiFunction<LlamaModel, LlamaContext, T> work) {
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null) throw new IllegalArgumentException("Model not loaded: " + modelName);
            if (!pool.modelConfig.isEmbeddings()) throw new IllegalStateException("Model not configured for embeddings.");
            
            LlamaContext ctx = null;
            try {
                ctx = pool.borrowContext(contextBorrowTimeoutMs);
                return work.apply(pool.model, ctx);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while waiting for context", e);
            } finally {
                if (ctx != null) pool.returnContext(ctx);
            }
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    private static float[] rankingScores(LlamaContext ctx, int[] tokens, int count) {
        try {
            if ((int) LlamaBindings.llama_pooling_type.invokeExact(ctx.ptr()) != PoolingType.RANK.getValue()) {
                throw new IllegalStateException("Not a reranking or classification model. If it is one, set poolingType(PoolingType.RANK)");
            }
            if (tokens.length == 0) throw new IllegalArgumentException("Nothing to score");
            int maxTokens = ctx.getModelConfig().getBatchSize();
            if (tokens.length > maxTokens) {
                throw new IllegalArgumentException(String.format("Text length %d tokens exceeds the batch size %d", tokens.length, maxTokens));
            }
            ctx.kvCache().clearKvCache();
            try (LlamaBatch batch = LlamaBatch.forTokens(tokens, 0, 0, true)) {
                int result = ctx.decoder().decode(batch);
                if (result != 0) throw new RuntimeException("Failed to decode batch (error code: " + result + ")");
            }
            MemorySegment scores = (MemorySegment) LlamaBindings.llama_get_embeddings_seq.invokeExact(ctx.ptr(), 0);
            if (scores.address() == 0L) throw new RuntimeException("The model produced no scores");
            return scores.reinterpret((long) count * Float.BYTES).toArray(ValueLayout.JAVA_FLOAT);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw NativeCalls.failure("Scoring failed", t);
        }
    }
    
    private float[] performEmbedding(LlamaModel model, LlamaContext ctx, ModelConfig config, String text, boolean truncate) {
        try {
            // Get the embedding size
            int n_embd = (int) LlamaBindings.llama_model_n_embd.invokeExact(model.ptr());
            
            // Get pooling type to determine strategy
            int poolingType = (int) LlamaBindings.llama_pooling_type.invokeExact(ctx.ptr());
            boolean isNone = poolingType == PoolingType.NONE.getValue();
            // Its result is a score or two, not an embedding
            if (poolingType == PoolingType.RANK.getValue()) throw new IllegalStateException("A reranking or classification model does not produce embeddings. Use rerank or classify");
            
            // Hard limit = batch size
            int maxTokens = config.getBatchSize();
            int[] tokens = model.tokenize(text, true, false);
            
            // Enforce limit
            if (tokens.length > maxTokens) {
                if (truncate) {
                    // Truncate to maxTokens – keep the first maxTokens tokens
                    tokens = Arrays.copyOf(tokens, maxTokens);
                    if (verbose) System.out.printf("[LlmService] Embedding truncated from %d to %d tokens%n", tokens.length, maxTokens);
                } else {
                    throw new IllegalStateException(String.format("Text length %d tokens exceeds maximum %d. Use truncate=true or split the input.", tokens.length, maxTokens));
                }
            }
            
            // Clear KV cache for fresh generation
            ctx.kvCache().clearKvCache();
            
            // Process batch - enable logits for last token
            try (LlamaBatch batch = LlamaBatch.forTokens(tokens, 0, 0, !isNone)) {
                int ret = ctx.decoder().decode(batch);
                if (ret != 0) throw new RuntimeException("Failed to decode batch (error code: " + ret + ")");            }
            
            // Retrieve computed embeddings
            if (poolingType == PoolingType.NONE.getValue()) {
                // Access the full token-level embedding buffer
                MemorySegment allEmbeds = (MemorySegment) LlamaBindings.llama_get_embeddings.invokeExact(ctx.ptr());
                // Offset to the last token: (tokens.length - 1) * n_embd * sizeof(float)
                long offset = (long) (tokens.length - 1) * n_embd * Float.BYTES;
                // The native pointer arrives as a zero-length segment, so size it before slicing
                return copyEmbedding(allEmbeds.reinterpret(offset + (long) n_embd * Float.BYTES).asSlice(offset), n_embd);
            } else {
                // Access the pooled sequence-level embedding buffer
                MemorySegment seqEmbed = (MemorySegment) LlamaBindings.llama_get_embeddings_seq.invokeExact(ctx.ptr(), 0);

                if (seqEmbed.address() == 0L) throw new RuntimeException("Model pooling failed to produce a sequence embedding.");

                return copyEmbedding(seqEmbed, n_embd);
            }
            
        } catch (Throwable e) {
            throw NativeCalls.failure("Embedding generation failed", e);
        }
    }
    
    /**
     * Copy embedding from memory segment to float array
     */
    private float[] copyEmbedding(MemorySegment embSeg, int n_embd) {
        MemorySegment safe = embSeg.reinterpret((long) n_embd * Float.BYTES);
        float[] result = new float[n_embd];
        for (int i = 0; i < n_embd; i++) {
            result[i] = safe.getAtIndex(ValueLayout.JAVA_FLOAT, i);
        }
        return result;
    }
    
    /**
     * Get information about a loaded model.
     *
     * @param modelName Model identifier
     * @return Model information, or {@code null} if not loaded
     */
    public ModelInfo getModelInfo(String modelName) {
        serviceLock.readLock().lock();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null) return null;
            LlamaModel model = pool.model;
            return new ModelInfo(
                    modelName,
                    TemplateDetector.getTemplateName(model.getChatTemplate()),
                    model.getParameterCount(),
                    model.getModelSizeGB(),
                    model.getLayerCount(),
                    model.getEmbeddingSize(),
                    pool.modelConfig,
                    pool.lastUsedMs,
                    pool.getPoolSize(),
                    pool.getAvailableCount()
            );
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    /**
     * Get all loaded models.
     * @return list of model info records
     */
    public List<ModelInfo> getLoadedModels() {
        serviceLock.readLock().lock();
        try {
            return loadedModels.keySet().stream()
                    .map(this::getModelInfo)
                    .filter(Objects::nonNull)
                    .toList();
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    /**
     * Evict a specific model, optionally saving its KV cache state.
     *
     * @param modelName The model identifier (filename)
     * @return true if evicted, false if not loaded
     */
    public boolean evictModel(String modelName) {
        lockForChange();
        try {
            ModelContextPool pool = loadedModels.get(modelName);
            if (pool == null) return false;

            String modelPath = pool.model.getPath();
            LlamaContext firstCtx = pool.firstAvailable();
            if (firstCtx != null) {
                ContextStateManager.snapshotContext(pool.model, firstCtx, pool.modelConfig)
                    .ifPresentOrElse(state -> {
                            evictedStates.put(modelPath, state);
                            if (verbose) System.out.printf("[LlmService] KV snapshot saved for %s (%.2f MB)%n", modelName, state.getSizeMB());
                        },
                        () -> System.err.println("[LlmService] Failed to snapshot " + modelName)
                    );
            }

            unloadModel(modelPath);
            if (verbose) System.out.println("Evicted model: " + modelName);
            return true;
        } finally {
            serviceLock.writeLock().unlock();
        }
    }
    
    /**
     * Evict least recently used model with KV cache snapshot.
     *
     * @return true if a model was evicted, false if no models loaded
     */
    public boolean evictLRU() {
        lockForChange();
        try {
            // Find LRU model
            if (loadedModels.isEmpty()) return false;
            Map.Entry<String, ModelContextPool> lruEntry = loadedModels.entrySet().stream()
                    .min(Comparator.comparingLong(e -> e.getValue().lastUsedMs))
                    .orElse(null);
            return lruEntry != null && evictModel(lruEntry.getKey());
        } finally {
            serviceLock.writeLock().unlock();
        }
    }
    
    /**
     * Get information about cached states
     *
     * @return a copy of the evicted state map
     */
    public Map<String, CachedContextState> getEvictedStates() {
        return new HashMap<>(evictedStates);
    }
    
    /**
     * Clear all cached states to free RAM
     */
    public void clearEvictedStates() {
        int count = evictedStates.size();
        evictedStates.clear();
        
        if (verbose) System.out.printf("Cleared %d cached states%n", count);
    }
    
    /**
     * Clear a specific cached state
     */
    public boolean clearEvictedState(String modelPath) {
        return evictedStates.remove(modelPath) != null;
    }
    
    /**
     * Get total memory used by cached states
     */
    public double getTotalCachedStateSizeMB() {
        return evictedStates.values().stream()
                .mapToDouble(CachedContextState::getSizeMB)
                .sum();
    }
    
    public boolean isVerbose() { return verbose; }
    
    /**
     * Enable or disable verbose console output
     */
    public void setVerbose(boolean verbose) { this.verbose = verbose; }

    /**
     * Get all loaded models
     *
     * @return set of loaded model names
     */
    public Set<String> getLoadedModelNames() {
        serviceLock.readLock().lock();
        try {
            return new HashSet<>(loadedModels.keySet());
        } finally {
            serviceLock.readLock().unlock();
        }
    }
    
    /**
     * Print service status including cached states
     */
    public void printStatus() {
        serviceLock.readLock().lock();
        try {
            System.out.println("=".repeat(60));
            System.out.println("LLM Service Status (Enhanced with Context Pooling)");
            System.out.println("=".repeat(60));
            System.out.println("Loaded Models:       " + loadedModels.size());
            System.out.println("Cached States:       " + evictedStates.size());
            System.out.println("Cached State Memory: " + String.format("%.2f MB", getTotalCachedStateSizeMB()));
            System.out.println("-".repeat(60));
            for (var entry : loadedModels.entrySet()) {
                ModelContextPool p = entry.getValue();
                System.out.printf("  [LOADED] %s (pool %d/%d available, age: %d ms)%n",
                        entry.getKey(), p.getAvailableCount(), p.getPoolSize(),
                        System.currentTimeMillis() - p.lastUsedMs);
            }
            for (var entry : evictedStates.entrySet()) {
                CachedContextState state = entry.getValue();
                System.out.printf("  [CACHED] %s (%.2f MB, age: %d ms)%n",
                        Paths.get(entry.getKey()).getFileName(), state.getSizeMB(), state.getAgeMs());
            }
            System.out.println("=".repeat(60));
        } finally {
            serviceLock.readLock().unlock();
        }
    }

    /**
     * Close the service and free all resources.
     * Blocks until all in‑flight operations have completed.
     */
    @Override
    public void close() {
        lockForChange();
        try {
            new ArrayList<>(loadedModels.keySet()).forEach(name -> {
                ModelContextPool pool = loadedModels.remove(name);
                if (pool != null) {
                    pool.close();
                    pool.model.close();
                }
            });
            // Clear cached states
            evictedStates.clear();
            
            // Free backend
            LlamaBindings.free();
        } finally {
            serviceLock.writeLock().unlock();
        }
    }
    
    /**
     * Model context pool
     */
    private static class ModelContextPool {
        final LlamaModel model;
        final ModelConfig modelConfig;
        /** One permit for each available context */
        private final Semaphore available = new Semaphore(0, true);
        /** The least recently used first */
        private final Deque<LlamaContext> availableContexts = new ArrayDeque<>();
        final Map<LlamaContext, PromptCache> allContexts = new ConcurrentHashMap<>();
        volatile long lastUsedMs;
        volatile boolean closed = false;
        private ChatTemplate chatTemplate;
        
        ModelContextPool(LlamaModel model, ModelConfig config, int poolSize) {
            this.model = model;
            this.modelConfig = config;
            this.lastUsedMs = System.currentTimeMillis();
            try {
                for (int i = 0; i < poolSize; i++) {
                    LlamaContext ctx = new LlamaContext(model, config);
                    allContexts.put(ctx, new PromptCache(ctx));
                    returnContext(ctx);
                }
            } catch (RuntimeException e) {
                close();
                throw e;
            }
        }
        
        LlamaContext borrowContext(long timeoutMs) throws InterruptedException {
            return borrowContext(timeoutMs, new int[0]);
        }
        
        /** The available context that holds the most of this prompt, or else the least recently used one */
        LlamaContext borrowContext(long timeoutMs, int[] prompt) throws InterruptedException {
            if (closed)
                throw new IllegalStateException("Model context pool is closed");
            if (timeoutMs <= 0) available.acquire();
            else if (!available.tryAcquire(timeoutMs, TimeUnit.MILLISECONDS))
                throw new LlmServiceTimeoutException("Context pool exhausted for model");
            lastUsedMs = System.currentTimeMillis();
            synchronized (availableContexts) {
                LlamaContext best = availableContexts.peekFirst();
                int most = 0;
                for (LlamaContext ctx : availableContexts) {
                    if (prompt.length == 0) break;
                    PromptCache cache = promptCache(ctx);
                    int reusable = cache.countReusable(prompt);
                    // A prompt that shares only a little, such as a short system prompt, is from another conversation
                    if (reusable > most && reusable >= cache.getPromptTokens() / 2) {
                        best = ctx;
                        most = reusable;
                    }
                }
                availableContexts.remove(best);
                return best;
            }
        }
        
        void returnContext(LlamaContext ctx) {
            if (closed || !allContexts.containsKey(ctx)) return;
            synchronized (availableContexts) {
                availableContexts.addLast(ctx);
            }
            available.release();
        }
        
        LlamaContext firstAvailable() {
            synchronized (availableContexts) {
                return availableContexts.peekFirst();
            }
        }
        
        PromptCache promptCache(LlamaContext ctx) {
            return allContexts.get(ctx);
        }
        
        void close() {
            closed = true;
            for (LlamaContext ctx : allContexts.keySet()) ctx.close();
            synchronized (availableContexts) {
                availableContexts.clear();
            }
            allContexts.clear();
        }
        
        /** The model's template, read on first use */
        synchronized ChatTemplate chatTemplate() {
            if (chatTemplate == null) chatTemplate = ChatTemplate.of(model);
            return chatTemplate;
        }
        
        int getPoolSize() { return allContexts.size(); }
        int getAvailableCount() {
            synchronized (availableContexts) {
                return availableContexts.size();
            }
        }
    }
    
    /**
     * The model's answer to a chat
     *
     * @param message    The answer, with its reasoning and tool calls apart
     * @param text       What the model wrote, with the template's markup
     * @param generation The token counts and the reason the answer ended
     */
    public record ChatResult(Message message, String text, GenerationResult generation) {}
    
    /**
     * Content and reasoning the model has just written
     *
     * @param content   New answer text, or empty
     * @param reasoning New reasoning text, or empty
     */
    public record ChatDelta(String content, String reasoning) {}
    
    /**
     * How well a document answers a query
     *
     * @param index Position of the document in the list that was given
     * @param score Higher is better. The range depends on the model
     */
    public record RerankResult(int index, float score) {}
    
    /** Score that a classification model gave to a label */
    public record LabelScore(String label, float score) {}
    
    /**
     * Model information record
     */
    public record ModelInfo(
            String fileName,
            String templateName,
            long paramCount,
            double sizeGB,
            int layerCount,
            int embeddingSize,
            ModelConfig modelConfig,
            long lastUsedMs,
            int poolSize,
            int availableContexts
    ) {
        @Override
        public String toString() {
            long ageMs = System.currentTimeMillis() - lastUsedMs;
            return String.format("Model[%.1fB params, %.2f GB, layers=%d, embd=%d, pool=%d/%d, age=%ds]",
                    paramCount / 1_000_000_000.0, sizeGB, layerCount, embeddingSize,
                    availableContexts, poolSize, ageMs / 1000);
        }
    }
}