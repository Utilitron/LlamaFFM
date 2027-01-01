# Test data from llama.cpp

These files check that LlamaFFM renders templates exactly as llama.cpp does. They come from
[llama.cpp](https://github.com/ggml-org/llama.cpp) build b13741 (commit 96585a55b40f7262bffabb0093e13ed3de24f4e7), which is under the MIT license.

- `engine-cases.jsonl`: the cases of llama.cpp's `tests/test-jinja.cpp`, without its text-to-speech cases. Each line has the template, the variables and llama.cpp's output, or for an error case a part of its error message.
- `templates/`: chat templates of popular models, from llama.cpp's `models/templates`. These families need no special code in llama.cpp.
- `requests.json`: the conversations rendered with each template.
- `expected/`: what llama.cpp's `common_chat_templates_apply` gave for each conversation on 1 January 2027, with the start token `<s>` and the end token `</s>`: the prompt, the generation prompt and which parts came from the messages, or the error.
- `caps.txt`: what llama.cpp's `jinja::caps_get` found for each template.
