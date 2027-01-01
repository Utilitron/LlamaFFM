# LlamaFFM 🦙

**Run local LLMs from plain Java with llama.cpp. No JNI, no separate server process.**

[![Release](https://img.shields.io/github/v/release/Utilitron/LlamaFFM)](https://github.com/Utilitron/LlamaFFM/releases)
[![Java 22+](https://img.shields.io/badge/Java-22%2B-blue)](https://openjdk.org/jeps/454)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

LlamaFFM calls the [llama.cpp](https://github.com/ggml-org/llama.cpp) library directly, inside your JVM, through Java's Foreign Function & Memory API (Project Panama). The jar is pure Java with no dependencies and no native glue code.

```java
try (var llm = new LlmService()) {
    String model = llm.loadModel("model.gguf");
    var chat = List.of(new ChatMessage(MessageRole.USER, "Why is the sky blue?"));
    llm.generateStreaming(model, chat, SamplerConfig.balanced(), System.out::print);
}
```

![The quick start running: a short Java file loads a model and streams an answer](docs/quickstart.gif)

*The [quick start](#quick-start) at real speed, on 4 CPU cores without a GPU.*

- **Chat** with streaming, using the chat template inside the model file
- **Embeddings** for search and RAG
- **Grammars** that force the output into a format, such as JSON
- **Long replies** that continue past the context size, on models that support it
- **Several requests at once**, through a pool of contexts per model
- **MoE models larger than your GPU**, with the most used experts cached in GPU memory (experimental, coming in 1.1.0)
- **[Spring AI](#spring-ai)** chat and embedding models, with tool calling

<!-- TODO before announcing 1.1.0: our own speed numbers, with the GPU, model, quantization and llama.cpp build. -->

## Quick Start

You need JDK 22 or later. These commands are for Linux x64. See [other platforms](#getting-llamacpp).

**1. Download llama.cpp, LlamaFFM and a small model** (about 1.1 GB):

```bash
curl -L https://github.com/ggml-org/llama.cpp/releases/download/b13741/llama-b13741-bin-ubuntu-x64.tar.gz | tar xz
cd llama-b13741
curl -LO https://github.com/Utilitron/LlamaFFM/releases/download/v1.0.0/LlamaFFM-1.0.0.jar
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

**2. Save this as `Chat.java`** in the same `llama-b13741` directory:

```java
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.sampling.LlamaSampler.SamplerConfig;
import ffm.llama.service.LlmService;

import java.util.List;

public class Chat {
    public static void main(String[] args) {
        try (var llm = new LlmService()) {
            String model = llm.loadModel("qwen2.5-1.5b-instruct-q4_k_m.gguf");
            var chat = List.of(
                new ChatMessage(MessageRole.SYSTEM, "You are a helpful assistant."),
                new ChatMessage(MessageRole.USER, "Explain in one sentence why the sky is blue.")
            );
            llm.generateStreaming(model, chat, SamplerConfig.balanced(), System.out::print);
        }
    }
}
```

**3. Run it.** There is nothing to compile:

```bash
export LLAMA_LIB_PATH="$PWD/libllama.so"
java --enable-native-access=ALL-UNNAMED -cp LlamaFFM-1.0.0.jar Chat.java
```

If loading the model fails, check that you started Java inside the `llama-b13741` directory. llama.cpp's prebuilt libraries look for their CPU and GPU backends in the working directory.

## Add It to Your Project

LlamaFFM is not on Maven Central yet. Download `LlamaFFM-1.0.0.jar` from the [1.0.0 release](https://github.com/Utilitron/LlamaFFM/releases/tag/v1.0.0) and add it to your local Maven repository:

```bash
mvn org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file -Dfile=LlamaFFM-1.0.0.jar
```

```xml
<dependency>
    <groupId>io.github.utilitron</groupId>
    <artifactId>LlamaFFM</artifactId>
    <version>1.0.0</version>
</dependency>
```

The `main` branch holds the next version, `1.1.0-SNAPSHOT`. To build and install it:

```bash
git clone https://github.com/Utilitron/LlamaFFM.git
cd LlamaFFM
mvn clean install
```

## Getting llama.cpp

Point LlamaFFM to your llama.cpp library. **LlamaFFM 1.1.0, now on `main`, works with any build from b10398 (August 2026) on**, see [Pointing to llama.cpp](#pointing-to-llamacpp-110). The released 1.0.0 is stricter: it works with build b13741 only, and refuses others at startup.

### Pointing to llama.cpp (1.1.0)

Set `LLAMA_LIB_PATH` to the llama library of any build from **b10398** (August 2026) on, whether you compiled it or downloaded it:

```bash
export LLAMA_LIB_PATH=/path/to/llama.cpp/build/bin/libllama.so
```

Newer builds work without any setup, unless llama.cpp changed one of its parameter structs since b13885. LlamaFFM then reads the new structs from that build's `llama.h`, which it finds by itself in llama.cpp's source tree or installation. Elsewhere, it stops with an error that asks you to set `LLAMA_HEADER_PATH` to `include/llama.h` from the same build.

On Windows, use b13800 or newer if your CPU has AMX, such as Intel Xeon from the 4th generation (Sapphire Rapids) on. Older builds corrupt the heap and crash when they close a model whose weights were repacked for AMX, which happens for Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS weights on the CPU. With an older build, load such models with `ModelConfig` `repackWeights(false)`.

If nothing fits the library, LlamaFFM refuses to start and says why. If your build lacks something, only that setting or function fails, with an `UnsupportedOperationException` that names it. `LlamaBindings.has("llama_...")` tells whether the library has a function.

### For LlamaFFM 1.0.0: Build b13741

[llama.cpp's b13741 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13741) has prebuilt libraries:

| Platform | File | Tested with LlamaFFM |
|----------|------|----------------------|
| Linux x64, CPU | `llama-b13741-bin-ubuntu-x64.tar.gz` | Yes |
| Linux x64, Vulkan GPU | `llama-b13741-bin-ubuntu-vulkan-x64.tar.gz` | Not this build. Vulkan was tested with build 8562 |
| Linux ARM64, CPU | `llama-b13741-bin-ubuntu-arm64.tar.gz` | Not yet |
| macOS, Apple silicon | `llama-b13741-bin-macos-arm64.tar.gz` | Not yet |
| Windows x64, CPU | `llama-b13741-bin-win-cpu-x64.zip` | Not yet |
| Windows x64, Vulkan GPU | `llama-b13741-bin-win-vulkan-x64.zip` | Not yet |

If you try one that is not tested yet, please [open an issue](https://github.com/Utilitron/LlamaFFM/issues) and say how it went.

Tell LlamaFFM where the library is in one of two ways:

- Set `LLAMA_LIB_PATH` to the absolute path of `libllama.so` (Linux), `libllama.dylib` (macOS) or `llama.dll` (Windows).
- Put the library's directory on the system library path: `LD_LIBRARY_PATH` on Linux, `PATH` on Windows.

With the prebuilt libraries, also start Java in the library's directory. If you [build llama.cpp yourself](https://github.com/ggml-org/llama.cpp/blob/b13741/docs/build.md) with shared libraries, its backends are linked in by default and any working directory is fine.

To use a GPU, take a build for it and set `gpuLayers(99)` in `ModelConfig`.

On Windows, with a CPU that has AMX (Intel Xeon from the 4th generation on), b13741 can crash when it closes a model with Q4_0, Q4_1, Q8_0 or K-quant weights on the CPU. It is a llama.cpp bug, fixed in b13800. LlamaFFM 1.0.0 cannot avoid it, because it works with b13741 only: use LlamaFFM 1.1.0 with b13800 or newer.

---

## Configuration

Settings marked **1.1.0** are on the `main` branch and not in the 1.0.0 release.

```java
ModelConfig config = ModelConfig.Builder.create()
    .gpuLayers(99)
    .contextSize(8192)
    .build();

String model = llm.loadModel("/path/to/model.gguf", config);
```

### ModelConfig Parameters
| Parameter | Description | Default |
|-----------|-------------|---------|
| `gpuLayers` | Layers to offload to GPU (99 = all) | 0 |
| `offloadKvToGpu` | Store KV cache on GPU | false |
| `useMmap` | Memory‑map model file | true |
| `useMlock` | Lock model in RAM | false |
| `contextSize` | Maximum token context | 2048 |
| `batchSize` | Tokens per decode batch | 512 |
| `cpuThreads` | Threads for CPU inference | #cores |
| `flashAttention` | Enable Flash Attention | false |
| `embeddings` | Enable embedding mode | false |
| `cacheTypeK` / `cacheTypeV` | KV cache type: `F32`, `F16`, `BF16`, `F8_E4M3` (FP8), `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0` or `IQ4_NL`. The `Q` and `IQ` types need `flashAttention` when used for values. 1.0.0 supports `F16`, `Q8_0` and `Q4_0`; the others are **1.1.0** | `F16` |
| `cpuMoe` | **1.1.0** · Keep the experts of all Mixture of Experts (MoE) layers in RAM | false |
| `cpuMoeLayers` | **1.1.0** · Keep the experts of the first N layers in RAM | 0 |
| `moeCacheMiB` | **1.1.0** · GPU cache for the experts in RAM, in MiB per context (experimental) | 0 (off) |
| `moeCacheCpuShare` | **1.1.0** · Share of the cache misses computed on the CPU, 0 to 1 (experimental) | 0 |

**1.1.0** · The builder has more settings, off or at llama.cpp's defaults unless you change them:

| Purpose | Settings |
|---------|----------|
| Loading | `loadMode`, `lazyMode`, `checkTensors`, `repackWeights`, `hostBuffers`, `metadataOverrides`, `loadProgress` |
| Longer context | `ropeScaling`, for example `RopeScaling.yarn(4)` |
| Prompt speed | `physicalBatchSize`, `batchThreads` |
| KV cache | `maxSequences`, `unifiedKvCache`, `fullSlidingWindowCache`, `kvOffloadDirectory` (experimental) |
| Embeddings | `poolingType`, `attentionType` |
| Computation | `autoFlashAttention`, `offloadOperations`, `bf16Activations` (experimental) |
| Several GPUs | `devices`, `splitMode`, `tensorSplit`, `mainGpu`, `tensorPlacement` |
| CPU cores | `threadPlacement` |
| Changing behavior | `loraAdapters`, `controlVectors` |

### Choosing GPUs (1.1.0)

`ComputeDevice.list()` names the devices that llama.cpp can use, with their free memory. Give those names to `devices`:

```java
ModelConfig config = ModelConfig.Builder.create()
    .gpuLayers(99)
    .devices("CUDA0", "CUDA1")
    .tensorSplit(3, 1)                              // Three quarters on the first GPU
    .tensorPlacement(Map.of("ffn_.*_exps", "CPU"))  // Tensors whose name matches stay in RAM
    .build();
```

- `devices()` without names keeps the model off the GPU.
- `ComputeDevice.addRemote("192.168.1.20:50052")` adds the GPUs of another machine that runs llama.cpp's `rpc-server`. The connection has no encryption or password, so only use it in a network you trust.
- On a server with several CPUs, call `BackendBindings.initNuma(NumaStrategy.DISTRIBUTE)` before loading a model.
- For a split model whose file names don't follow llama.cpp's pattern, pass the list of files to `LlamaModel`.

### LoRA Adapters and Control Vectors (1.1.0)

A LoRA adapter adds training to a model without replacing its file. A control vector steers a model in one direction, such as a happier tone. Both are GGUF files, each with a strength:

```java
ModelConfig config = ModelConfig.Builder.create()
    .loraAdapters(Map.of(Path.of("shakespeare-lora.gguf"), 1.0f))
    .controlVectors(Map.of(Path.of("happy.gguf"), 0.8f))
    .build();
```

To change them while a model is loaded, use `model.loadLoraAdapter(path)` with `context.setLoraAdapters(Map.of(adapter, 0.5f))`, and `context.setControlVector(ControlVector.load(path))`.

### Running MoE Models Larger than the GPU (1.1.0)

Keep the experts in RAM and the rest of the model on the GPU, and give the most used experts a cache in GPU memory:

```java
ModelConfig config = ModelConfig.Builder.create()
    .gpuLayers(99)
    .offloadKvToGpu(true)
    .cpuMoe(true)
    .moeCacheMiB(8192)
    .useMmap(false)
    .contextSize(8192)
    .build();

llm.loadModel("/path/to/moe-model.gguf", config, 1);
```

- Every context has its own cache, and `loadModel` creates 4 contexts unless you pass a pool size. The 1 above keeps it to a single 8 GiB cache.
- `useMmap(false)` loads the experts into pinned memory, which uploads faster, but they must fit in RAM. Keep mmap for models larger than the RAM.
- If the cache cannot hold the experts of one token, creating the context fails. `LlamaBindings.enableLogging()` shows the reason, and the size and hit rate of the cache.
- `moeCacheCpuShare` can help when RAM is fast compared to the link to the GPU. Measure it, and leave at least 2 CPUs free with `cpuThreads`.

llama.cpp describes the details in [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/b13741/docs/moe-cache.md). Its automatic sizing (`--moe-cache-fit`) is part of its own tools, not of the library.

### Sampling

**Predefined configurations:**
- `greedy()` – Deterministic, picks highest probability token.
- `balanced()` – Temperature 0.7, Top‑P 0.9, Top‑K 40.
- `creative()` – Temperature 0.9, Top‑P 0.95.
- `precise()` – Temperature 0.3, Top‑K 10.

**Custom sampler:**
```java
LlamaSampler.SamplerConfig custom = LlamaSampler.SamplerConfig.builder()
    .temperature(0.8f)
    .topP(0.95f)
    .topK(50)
    .build();
```

**Other samplers (1.1.0)** are off until you set them on the builder:

| Setting | Effect |
|---------|--------|
| `penalties` | Repetition, frequency and presence penalties. They count the prompt too |
| `dry` | Penalizes continuing a sequence that already appeared |
| `xtc` | Sometimes removes the most likely tokens, for more varied text |
| `typicalP`, `topNSigma` | More ways to drop unlikely tokens |
| `dynamicTemperature` | Lowers or raises the temperature with the model's certainty |
| `mirostat`, `adaptiveP` | Pick the token in place of random sampling |
| `logitBias` | Makes chosen token IDs more or less likely, or bans them |
| `infill` | For fill-in-the-middle prompts |

```java
LlamaSampler.SamplerConfig lessRepetitive = LlamaSampler.SamplerConfig.builder()
    .penalties(LlamaSampler.Penalties.repeat(1.1f))
    .dry(LlamaSampler.Dry.of(0.8f))
    .build();
```

`gpuSampling(true)` on the builder runs these on the GPU as part of the decode, so that the scores of the whole vocabulary need not be copied to the CPU for each token. What the GPU cannot do, such as DRY or a grammar, still runs on the CPU, with everything after it. llama.cpp marks this as experimental. With `dynamicTemperature` after `topP` or `minP`, llama.cpp's GPU sampler also counts the tokens those already dropped, so it picks another temperature than on the CPU, and the text can differ.

In 1.1.0, a grammar can also start partway through the output, for example at a tool call: `LlamaGrammar.startingAt(gbnf, "<tool_call>")`.

**JSON schemas (1.1.0)** make the model write only JSON that matches them:

```java
String schema = """
    {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
     "required": ["name", "age"]}""";
SamplerConfig config = SamplerConfig.builder().grammar(LlamaGrammar.fromJsonSchema(schema)).build();
```

`ModelConfig.jsonSchema(schema)` does the same for every generation with the model. `JsonSchemaGrammar` turns a schema into the grammar, as llama.cpp does, and `Json` reads and writes JSON without any dependency.

### Saving and Restoring Text (1.1.0)

`ContextStateIO` keeps a processed prompt, so it doesn't have to be processed again, even after a restart. The 0 is the sequence, which only changes if you use several:

```java
ContextStateIO state = context.contextStateIO();

state.saveSequenceToFile("prompt.bin", 0, tokens);
int[] saved = state.loadSequenceTokensFromFile("prompt.bin", 0);

byte[] copy = state.saveSequence(0);   // or in memory
state.loadSequence(copy, 0);
```

`saveStateToFile` and `loadStateFromFile` do the same for all sequences at once. A file only fits the same model with the same cache settings. Pass `SequenceStateOption.PARTIAL_ONLY` to copy only the sliding window or recurrent state, and `ON_DEVICE` to leave the data on the GPU.

On models with a sliding window, such as Gemma 3, llama.cpp leaves out the tokens that the window has already dropped. The cache is then laid out differently, so rounding differs, and a restored text can continue with other words.

### Model Information

`LlamaModel` reads what the model file says about itself:

```java
model.getArchitecture();      // encoder, recurrent or diffusion model, dimensions, quantization
model.getMetadata();          // every setting in the file
model.getSpecialTokens();     // including those for fill-in-the-middle
model.recommendedSampling();  // a SamplerConfig builder with the settings the model recommends
```

`LibraryInfo.read()` tells which llama.cpp library is loaded and what it supports.

### Quantizing Models (1.1.0)

Make a smaller version of a model, best from the F16 or BF16 file:

```java
ModelQuantizer.quantize(Path.of("model-f16.gguf"), Path.of("model-q4.gguf"), ModelFileType.Q4_K_M);

// The smallest types need an importance matrix, which many model pages offer
QuantizeConfig config = QuantizeConfig.builder(ModelFileType.IQ3_M)
    .importanceMatrix(ImportanceMatrix.load(Path.of("model.imatrix")))
    .build();
ModelQuantizer.quantize(Path.of("model-f16.gguf"), Path.of("model-iq3.gguf"), config);
```

`targetSizeBytes` chooses the type of each tensor to reach a file size. Other settings change the metadata, choose the types of single tensors or leave out layers.

`LlamaModel.save` writes a loaded model to a file. For this, load it with `repackWeights(false)`.

### Training (1.1.0)

Fine-tune a model on your own text, so that it continues texts like it. llama.cpp marks this as experimental. It needs llama.cpp b11320 or newer, and trains only 32-bit float weights, which in a quantized model are just the few norm weights, so first make an F32 copy, and load it with `useMmap(false)`:

```java
ModelQuantizer.quantize(Path.of("model-f16.gguf"), Path.of("model-f32.gguf"), ModelFileType.F32);

ModelConfig config = ModelConfig.Builder.create().useMmap(false).repackWeights(false).build();
try (LlamaModel model = new LlamaModel("model-f32.gguf", config)) {
    List<EpochResult> results = ModelTrainer.train(model, Files.readString(Path.of("notes.txt")),
        TrainingConfig.builder().epochs(3).learningRate(1e-5f).build());
    model.save(Path.of("model-trained.gguf"));
}
```

The weights, their gradients and two more copies for the AdamW optimizer must fit in memory, about 16 bytes for each parameter. `LlamaModel.withNewWeights` makes a model with fresh weights, to train it from scratch.

### Reranking and Classification (1.1.0)

A reranking model sorts search results by how well they answer a question. Load it with `embeddings` and the `RANK` pooling type:

```java
ModelConfig config = ModelConfig.Builder.create().embeddings(true).poolingType(PoolingType.RANK).build();
String reranker = llm.loadModel("qwen3-reranker-0.6b-q8_0.gguf", config, 1);

for (var result : llm.rerank(reranker, "What is the capital of France?", documents)) {
    System.out.println(result.score() + " " + documents.get(result.index()));
}
```

Scores are only comparable within one model. `llm.classify(model, text)` gives the score of each label of a classification model.

### Batches and Encoder Models (1.1.0)

`LlamaBatch` can put a token in several sequences at once, and take embeddings in place of tokens with `addEmbedding`. Embeddings need a llama.cpp build with `llama_batch_ext`.

Models with an encoder, such as T5, work with `LlmService` and `GenerationSession` like any other. The whole input must fit in `physicalBatchSize`, which is 512 by default.

To stop a long prompt while the model is still reading it, set a check on the context. Only the CPU and Metal run it:

```java
context.setAbortCheck(() -> cancelled.get());
```

### Speculative Decoding (1.1.0)

A drafter guesses the next few tokens, and the model checks all of them in one pass, so it writes several tokens for the cost of about one. The model keeps only the guesses it would have picked itself, so the text is the same as without a drafter, up to rounding. Checking several tokens in one pass rounds a little differently, which can swap two tokens whose scores are nearly equal. That showed on a GPU, where the text then went on differently.

```java
GenerationSession session = GenerationSession.builder()
        .model(model).context(context)
        .drafter(new NgramDrafter(), 16)   // at most 16 guesses at a time
        .build();
```

`NgramDrafter` copies what followed the last few tokens earlier in the text. It needs no second model and helps most when the answer repeats the prompt, as in editing code. `DraftModelDrafter` asks a small model with the same vocabulary, such as Qwen2.5 0.5B for a larger Qwen2.5:

```java
try (LlamaModel small = new LlamaModel("qwen2.5-0.5b-instruct-q4_k_m.gguf", config);
     DraftModelDrafter drafter = new DraftModelDrafter(small, model, 4096)) {
    // use .drafter(drafter, 16)
}
```

The 4096 is the draft model's context size. Another constructor takes a whole `ModelConfig` and how sure the draft model must be to keep guessing, 0.75 by default. Recurrent and hybrid models such as Mamba, encoder models, and sampling on the GPU can't be used with a drafter. On a CPU a draft model usually costs as much as it saves unless it is much smaller than the main model.

### Chat Templates (1.1.0)

`ChatTemplate` renders a model's own Jinja chat template the way llama.cpp does, with a Java port of llama.cpp's template engine. It reads messages, tools, earlier tool calls and reasoning, and no extra library is needed.

```java
ChatTemplate template = ChatTemplate.of(model);
ChatPrompt prompt = template.apply(ChatRequest.builder()
        .message(Message.system("You are terse."))
        .message(Message.user("What's the weather in Paris?"))
        .tool(new ChatTool("get_weather", "Get the weather in a city",
                "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}"))
        .enableThinking(false)
        .build());
session.prefill(prompt.tokenize(model));
```

`tokenize` reads special tokens only in the template's own text, so a user who types `<|im_end|>` can't end their turn early. `template.getCaps()` tells what the template supports, such as tools or a system role. Where a template lacks something, LlamaFFM makes the same fixes as llama.cpp, such as joining the system message into the first user message. `ffm.llama.jinja.Template` renders any other Jinja template.

`LlmService.chat` does the rest, as llama.cpp's server does. The request's tools and JSON schema become a grammar, so the model writes a tool call or JSON in the template's own format, and the answer comes back with its content, reasoning and tool calls apart:

```java
LlmService.ChatResult result = llm.chat(name, request, SamplerConfig.greedy(), 0, delta -> {
    System.out.print(delta.content());   // the answer without the template's markup
    return true;
});
for (ToolCall call : result.message().toolCalls()) {
    System.out.println(call.name() + " " + call.arguments());
}
```

Send the tool's answer back with `Message.assistant("", result.message().toolCalls())` and `Message.tool(id, name, content)`. This works for the templates llama.cpp reads on its own, and for the 22 model families it has code for, such as DeepSeek, GPT-OSS, Kimi K2, Gemma 4, LFM2 and Ministral 3. `ChatPrompt.samplerGrammar(model)` and `ChatPrompt.parse` give the same with a `GenerationSession`.

---

### Images and Audio (1.1.0)

Models that see or hear come with a second file, the projector, usually named `mmproj-*.gguf`. It needs llama.cpp's `libmtmd`, which LlamaFFM finds next to the llama library, or set `LLAMA_MTMD_PATH`. Builds from b10660 on work.

```java
try (MultimodalProjector projector = new MultimodalProjector(model, "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf");
     Media image = Media.fromFile(projector, Path.of("photo.jpg"));
     MediaPrompt prompt = projector.tokenize(
             "<|im_start|>User:" + projector.getMarker() + "What is in this picture?<end_of_utterance>\nAssistant:", image)) {
    session.prefill(projector, prompt);
    System.out.println(session.generateToString(100));
}
```

Each marker in the text is replaced by the next image or audio. The prompt has to follow the model's own chat format. `Media.fromFile` reads JPEG, PNG, GIF, BMP, TGA and PNM images, and WAV, MP3 and FLAC audio. `Media.fromRgb` and `Media.fromAudio` take pixels or samples instead. `MultimodalProjector.capabilities(path)` tells what a projector file can do without loading it.

Videos work with any model that sees. llama.cpp takes frames from the video, 4 a second by default, and writes the time between them in the format the model knows, such as Qwen3-VL's or LFM3's:

```java
Media video = Media.fromFile(projector, Path.of("clip.mp4"), VideoOptions.defaults().withFps(1));
```

llama.cpp reads videos with ffmpeg, which must be installed, with a `libmtmd` built with `MTMD_VIDEO`. `projector.supportsVideo()` tells whether it is. Without ffmpeg, pass your own `VideoDecoder` with `VideoOptions.withDecoder`, and llama.cpp asks it for the frames. The frames are read while the prompt is tokenized, so a video goes into one prompt only. `Media.probe(bytes, options)` tells what a file holds, and its size and length, without decoding it.

Some models write down speech as it arrives, such as LFM3-Audio, Voxtral Realtime, Gemma 4 and VibeVoice ASR. `projector.supportsAudioStream()` tells whether a projector can. `LiveTranscriber` runs it as llama.cpp's server does:

```java
try (LiveTranscriber live = new LiveTranscriber(projector, context)) {
    while (recording) System.out.print(live.push(nextSamples()));   // at projector.getAudioSampleRate()
    System.out.print(live.finish());
}
```

`pause()` writes down what was said so far and takes more audio after it. `AudioResampler` changes a microphone's rate, such as 48 kHz, to the projector's. `AudioStream` is the lower-level stream, for other uses. For an audio file, `TranscriptionPrompt.of(model, language, seconds, context)` gives the prompt that llama.cpp uses for the model, such as `Perform ASR in German.` for LFM3-Audio.

Some projectors speak, such as those of LFM3-Audio, Qwen3-TTS, Kokoro and Chatterbox. `SpeechSynthesizer` runs them as llama.cpp's `llama-tts` does:

```java
try (SpeechSynthesizer tts = new SpeechSynthesizer(projector, context)) {
    Speech speech = tts.speak("Hello world", SpeechOptions.defaults().withVoice("male"));
    Files.write(Path.of("hello.wav"), speech.toWav());
}
```

`speak(text, options, piece -> ...)` hands over the audio as it is made. `SpeechSynthesizer.info(projector)` tells whether a projector can speak, its sample rate and its voices. `SpeechOptions` sets the language, the voice or a recording of a voice to copy, the sampling of the audio, and the speed and loudness for the models that take them.

Many speech models turn text into what they say with their `tts` chat template: numbers, money, times, abbreviations, and the pronunciation of each word from dictionaries stored in the model. `SpeechSynthesizer` renders that template as llama.cpp does, with its text normalization functions (`tts_norm_scan`, `tts_norm_sub`, `tts_dict` and `tts_g2p`), so `tts.prompt(text, language, voice)` gives the same prompt as llama.cpp.

Models that read images with non-causal attention, such as Gemma 3, need a physical batch as large as an image's tokens. A model that places image tokens in two dimensions, such as Qwen2-VL, takes more positions than tokens, which `MediaPrompt.getPositionCount()` reports.

## Spring AI

[LlamaFFM-SpringAI](https://github.com/Utilitron/LlamaFFM-SpringAI) puts LlamaFFM behind Spring AI's `ChatModel` and `EmbeddingModel`:

```java
var chatModel = new LlamaFFMChatModel(llm, model);
String answer = ChatClient.create(chatModel).prompt("Why is the sky blue?").call().content();
```

| Spring AI version | Branch |
|-------------------|--------|
| 2.x | `main` |
| 1.x | `release/1.x` |

---

## Running the Tests

`mvn test` runs the unit tests, which need neither llama.cpp nor a model.

The integration tests need the llama.cpp library and a GGUF model. Put the model in `src/test/resources`, then set `LLAMA_TEST_MODEL_RESOURCE` to its file name:

```bash
export LLAMA_LIB_PATH=/path/to/libllama.so
export LLAMA_TEST_MODEL_RESOURCE=model.gguf
mvn verify -Pintegration-tests
```

The MoE cache test also needs a llama.cpp build with a GPU backend, and `LLAMA_TEST_MOE_MODEL_RESOURCE` set to a MoE model in the same directory.

---

## Contributing

Bug reports, questions and pull requests are welcome. Good places to start:

- Try LlamaFFM on macOS, Windows or a GPU and report what happens.
- Add llama.cpp functions that are not covered yet.
- Improve the documentation and examples.

If LlamaFFM is useful to you, a star helps other Java developers find it.

## License

LlamaFFM and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) are both under the [MIT License](LICENSE).

Thanks to [llama.cpp](https://github.com/ggml-org/llama.cpp) for the inference engine, and to [Project Panama](https://openjdk.org/projects/panama/) for making native calls possible without JNI.
