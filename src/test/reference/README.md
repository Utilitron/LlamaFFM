# llama.cpp reference programs

Some tests compare LlamaFFM's Java ports with what llama.cpp itself does. The expected
results in `src/test/resources` come from the small C++ programs here, built against the
llama.cpp build that LlamaFFM targets. Run them again after moving to a newer build, and
commit the new expected files with the change.

Build one against a llama.cpp checkout (`L`) that has been built with CMake:

```sh
L=/path/to/llama.cpp
g++ -std=c++17 -O1 -I$L/common -I$L/vendor -I$L/include -I$L/ggml/include \
    chat/autoref.cpp -L$L/build/bin -L$L/build/common \
    -lllama-common -lllama-common-base -lllama -lggml-base \
    -o autoref -Wl,-rpath,$L/build/bin
```

## PEG parsers (`peg/`)

Used by `PegParserTest` and `ChatPegBuilderTest`, with the files in `src/test/resources/peg`.

- `mkdsl.py` writes the parser cases: `python3 mkdsl.py` writes `dsl-cases.json`, which is
  `parser-cases.json`.
- `dslref parser-cases.json > parser-expected.json` parses each case's inputs with llama.cpp's
  PEG parser.
- `pegref builder-cases.json > builder-expected.json` builds llama.cpp's tool call parsers and
  grammars for each case and parses its outputs.

## Chat templates (`chat/`)

Used by `AutoParserTest`, with the files in `src/test/resources/chat/auto`.

`autoref template.jinja scenarios.json out.json` loads a template as llama-server does and
writes the dialect llama.cpp picks for it, or the result of its automatic format analysis,
and then for each scenario the prompt, grammar, triggers and the parses of each answer,
streamed one character at a time and then complete.

```sh
cd src/test/resources/chat/auto
for t in templates/*.jinja; do
  n=$(basename "$t" .jinja)
  autoref "$t" scenarios.json "/tmp/ref/$n.json"
done
```

A template with a dialect goes into `dialects.txt` (name, tab, dialect). A template that the
analysis handles goes into `templates.txt`, and its output into `expected/`.
