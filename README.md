# LlamaFFM 🦙
High-performance, Zero-JNI Java bindings for llama.cpp

LlamaFFM is a modern Java bridge for the llama.cpp inference engine. 
This project utilizes Project Panama (Foreign Function & Memory API) to provide near-native performance with the safety and ergonomics of modern Java (JDK 22+).


## Key Features:
- Zero JNI Overhead: Direct native calls using the FFM API (java.lang.foreign), bypassing the "JNI tax" and complex C++ glue code.
- Modern Memory Management: Leverages java.lang.foreign.Arena for deterministic, safe, and efficient off-heap memory management.
- Type-Safe Structs: Full mapping of llama_model, llama_context, and llama_batch to Java MemorySegment layouts.
- GPU Accelerated: Built-in support for CUDA, ROCm, Vulkan, and Metal backends via the underlying llama.cpp shared library.
- Low-Level Control: Designed for building AI kernels and multi-agent frameworks where VRAM management and inference speed are critical.

---

## Installation

### Prerequisites
- JDK 22 or later
- Compiled llama.cpp shared library for your platform:
  - Linux: `libllama.so`
  - macOS: `libllama.dylib`
  - Windows: `llama.dll`
- (Optional) CUDA/ROCm/Vulkan/Metal drivers for GPU acceleration

**Validated Build**: 13741 (Commit: 96585a55b)

llama.cpp passes its parameter structs by value and changes them between builds. LlamaFFM checks the loaded library at startup and refuses one whose structs do not match, so use the validated build or update the layouts in `LlamaBindings` from that build's `include/llama.h`.

**Compiler**: GCC 13.3.0

**Tested OS**: Linux (Ubuntu), CPU backend. Build 8562 was tested on Ubuntu/Mint with the Vulkan backend.


### Maven Dependency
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

### Building from Source
The `main` branch holds the next version, `1.1.0-SNAPSHOT`. To build and install it:

```bash
git clone https://github.com/Utilitron/LlamaFFM.git
cd LlamaFFM
mvn clean install
```

## Native Library Loading

LlamaFFM requires the compiled llama.cpp shared library for your platform:
- **Linux:** `libllama.so`
- **macOS:** `libllama.dylib`
- **Windows:** `llama.dll`

The library is loaded at startup. You can provide it in one of two ways:

### Option 1: System Library Path
Place the shared library in a directory included in your system's library search path:
- **Linux/macOS:** `LD_LIBRARY_PATH` or standard locations (`/usr/lib`, `/usr/local/lib`)
- **Windows:** `PATH` environment variable or system directories

### Option 2: Environment Variable
Set the `LLAMA_LIB_PATH` environment variable to the absolute path of the shared library:
```bash
export LLAMA_LIB_PATH=/path/to/libllama.so
```

## Quick Start

```java
import ffm.llama.config.ModelConfig;
import ffm.llama.message.ChatMessage;
import ffm.llama.message.MessageRole;
import ffm.llama.service.LlmService;

import java.util.List;

public class QuickStart {
    public static void main(String[] args) {
        try (LlmService service = new LlmService()) {
            // Load model with GPU offloading
            ModelConfig config = ModelConfig.Builder.create()
                .gpuLayers(99)
                .contextSize(4096)
                .batchSize(512)
                .build();
            
            service.loadModel("/path/to/model.gguf", config);
            
            var conversation = List.of(
                new ChatMessage(MessageRole.SYSTEM, "You are a helpful assistant."),
                new ChatMessage(MessageRole.USER, "Explain Project Panama in one sentence.")
            );
            
            String response = service.generate("model.gguf", conversation);
            System.out.println(response);
        }
    }
}
```

---

## Configuration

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
| `cacheTypeK` / `cacheTypeV` | KV cache type: `F32`, `F16`, `BF16`, `F8_E4M3` (FP8), `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0` or `IQ4_NL`. The `Q` and `IQ` types need `flashAttention` when used for values | `F16` |
| `cpuMoe` | Keep the experts of all Mixture of Experts (MoE) layers in RAM | false |
| `cpuMoeLayers` | Keep the experts of the first N layers in RAM | 0 |
| `moeCacheMiB` | GPU cache for the experts in RAM, in MiB per context (experimental) | 0 (off) |
| `moeCacheCpuShare` | Share of the cache misses computed on the CPU, 0 to 1 (experimental) | 0 |

The builder has more settings, off or at llama.cpp's defaults unless you change them:

| Purpose | Settings |
|---------|----------|
| Loading | `loadMode`, `lazyMode`, `checkTensors`, `repackWeights`, `hostBuffers`, `metadataOverrides`, `loadProgress` |
| Longer context | `ropeScaling`, for example `RopeScaling.yarn(4)` |
| Prompt speed | `physicalBatchSize`, `batchThreads` |
| KV cache | `maxSequences`, `unifiedKvCache`, `fullSlidingWindowCache`, `kvOffloadDirectory` (experimental) |
| Embeddings | `poolingType`, `attentionType` |
| Computation | `autoFlashAttention`, `offloadOperations`, `bf16Activations` (experimental) |

### Running MoE Models Larger than the GPU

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

service.loadModel("/path/to/moe-model.gguf", config, 1);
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

**Other samplers** are off until you set them on the builder:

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

A grammar can also start partway through the output, for example at a tool call: `LlamaGrammar.startingAt(gbnf, "<tool_call>")`.

### Model Information

`LlamaModel` reads what the model file says about itself:

```java
model.getArchitecture();      // encoder, recurrent or diffusion model, dimensions, quantization
model.getMetadata();          // every setting in the file
model.getSpecialTokens();     // including those for fill-in-the-middle
model.recommendedSampling();  // a SamplerConfig builder with the settings the model recommends
```

`LibraryInfo.read()` tells which llama.cpp library is loaded and what it supports.

---

## Spring AI

[LlamaFFM-SpringAI](https://github.com/Utilitron/LlamaFFM-SpringAI) provides Spring AI chat and embedding models on top of LlamaFFM:

| Branch | Spring AI version |
|--------|-------------------|
| `main` | 2.x |
| `release/1.x` | 1.x |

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

## License

LlamaFFM is licensed under the [MIT License](LICENSE).  
llama.cpp is licensed under the [MIT License](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE).

---

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.  
Focus areas:
- Expanding the binding coverage of llama.cpp APIs.
- Adding support for more backends (Vulkan, SYCL).
- Improving documentation and examples.

## Acknowledgments

- [llama.cpp](https://github.com/ggml-org/llama.cpp) – The incredible C++ inference engine.
- [Project Panama](https://openjdk.org/projects/panama/) – For native interop without JNI.
