# Models

Every model was scored with `tests/eval_models.py` on the 8 made-up orders in `tests/samples/`: items found,
quantities, prices and sizes, with points off for extra items. The samples are mostly German groceries, so other
languages and shops may do better or worse.

Local models are downloaded from Hugging Face and come with their own licenses and terms, listed on each model's page.

## OpenRouter: small paid models

These got everything right on all 8 orders (screenshot included), in two runs each in December 2026. The last column
is a harder test, one run each: computer-made phone screenshots with 20, 35 and 45 items, counting the items that came
out completely right.

| `OPENROUTER_MODEL` | Average time | Cost per order | Long screenshots |
|---|---|---|---|
| `qwen/qwen4-35b-a3b` | 1.4 s | $0.0002 | 100/100 |
| `deepseek/deepseek-v4.1-flash-1214` | 1.6 s | $0.0002 | 100/100 |
| `openai/gpt-6-luna` | 1.7 s | $0.0002 | 100/100 |
| `thinkingmachines/inkling-2-mini` | 2.2 s | $0.0003 | 98/100 |
| `anthropic/claude-haiku-5.5` | 2.6 s | $0.0005 | 55/55 (the longest was over its size limit) |
| `google/gemma-4-26b-a4b-it` | 1.9 s | $0.0002 | 86/100, some sizes made up |

A good setup is `OPENROUTER_MODEL=qwen/qwen4-35b-a3b` with
`OPENROUTER_FALLBACK_MODELS=deepseek/deepseek-v4.1-flash-1214,openrouter/free`. The page and the command line show
what each order cost and, if the key has a credit limit, how much of it is left.

## OpenRouter: free models

The default, `openrouter/free`, sends each request to a free model that is currently available. They are shared and
often busy, so expect waits and failures. The app helps where it can:

- It turns reasoning off, because free reasoning models can think for minutes.
- When a model is rate-limited or can't turn reasoning off, it asks again, which often lands on a different one.
- After 4 tries, or without an answer within `OPENROUTER_TIMEOUT` seconds, it moves on to
  `OPENROUTER_FALLBACK_MODELS`.

Most free models are run by providers that may train on what you send. OpenRouter only uses them if you allow it at
https://openrouter.ai/settings/privacy. Naming one directly without allowing it fails with a "training violation"
message. The default fallbacks don't need that permission.

## Local models

Measured on an RX 7900 XTX with Vulkan. Times are per order, once the model is loaded.

| `LOCAL_MODEL` | Download | Score | Time |
|---|---|---|---|
| `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` **(default)** | 3.4 GB | 97% | 2–5 s |
| `ggml-org/gemma-4-E4B-it-GGUF:Q4_0` | 5.2 GB | 90%† | 3–9 s† |
| `ggml-org/gemma-4-E2B-it-GGUF:Q4_0` | 3.4 GB | 90%† | 2–5 s† |
| `ggml-org/Qwen3-VL-2B-Instruct-GGUF:Q8_0` | 2.3 GB | 82%* | 1.3–3 s† |
| `ggml-org/LFM3-1.7B-GGUF:Q4_K_M` (text only) | 1.1 GB | 78%* | 1.5–2 s† |
| `ggml-org/Qwen3.5-0.8B-GGUF:Q8_0` (text only) | 0.8 GB | 76%* | 1–1.5 s† |

\* scored with an earlier prompt, without the screenshot sample.
† measured before a change that made the default model about 1.5× faster.

Models below 4B parameters start listing fees and "you may also like" products as items, and mix up quantities.

**Known weakness:** with "Avocado, 2 pieces, 1×", the default local model tends to answer 2 × Avocado instead of one
pack of 2. The paid models above get this right.

`LLAMA_CPP_VARIANT` picks the llama.cpp build. The default, `vulkan`, works with AMD, NVIDIA and Intel graphics cards
and falls back to the processor. `cpu`, `cuda-13.5` and `rocm-10.0` are also available. macOS always uses its own
build.
