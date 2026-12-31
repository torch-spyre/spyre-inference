# Supported Models

`spyre-inference` is a vLLM platform plugin: it can only serve an architecture
that vLLM's own model registry already knows about. The tables below cover
every such architecture with a known adapter or generic code path on Spyre,
and record how far each one actually gets on real IBM Spyre (AIU) hardware
today. Architectures that vLLM's registry does not carry at all are out of
scope for this plugin and are not listed here.

Status is evidence-based, not aspirational: rows marked 🚧 are real,
reproduced failures, usually in a torch-spyre op or layout limitation, not a
missing checklist item. Where the cause is known it's called out in the
Notes column; several share a root cause across architectures (for example,
the device-placement bug affecting `BertForSequenceClassification` and
`ModernBertForSequenceClassification`).

## Feature legend

| Symbol | Meaning |
| --- | --- |
| ✅ | Supported |
| ⚠️ | Partial support, or not independently confirmed |
| 🚧 | Not yet supported |

LoRA adapter support is still in development for Spyre (see
[torch-spyre#3851](https://github.com/torch-spyre/torch-spyre/issues/3851)-adjacent
layout work) and isn't available for any architecture yet, so every row below
carries the same 🚧 in that column until it lands.

## Text-only language models

### Generative models (text generation)

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `llama` | Llama 2 / 3 | `meta-llama/Llama-3.1-8B-Instruct` | ✅ | 🚧 | |
| `qwen2` | Qwen2 | `Qwen/Qwen2.5-7B-Instruct` | ✅ | 🚧 | |
| `qwen3` | Qwen3 | `Qwen/Qwen3-8B` | ✅ | 🚧 | |
| `mistral` | Mistral | `mistralai/Mistral-7B-Instruct-v0.3` | ✅ | 🚧 | |
| `mistral3` (text backbone) | Ministral 3 | `mistralai/Ministral-3-14B-Instruct-2512` | ✅ | 🚧 | |
| `phi3` | Phi-3 | `microsoft/Phi-3-mini-4k-instruct` | ✅ | 🚧 | |
| `granite_swa` | Granite 4.1 | `ibm-granite/granite-4.1-8b` | ✅ | 🚧 | |
| `granitemoe_swa` | Granite 5.1 | — | ✅ | 🚧 | |
| `granitemoe` / `granitemoeshared` | Granite 3.x MoE | `ibm-granite/granite-3.1-3b-a800m-instruct` | ✅ | 🚧 | |
| `gemma4_unified` / `gemma4` | Gemma 4 (dense, PLE/KV-share) | — | ✅ | 🚧 | |
| `gemma4` MoE | Gemma 4 26B-A4B | `google/gemma-4-26B-A4B-it` | ✅ | 🚧 | |
| `gemma3_text` / `gemma3` | Gemma 3 | `google/gemma-3-1b-it` | ✅ | 🚧 | |
| `muse_glimmer` (text) | Muse Glimmer | — | ✅ | 🚧 | |
| `gemma2` | Gemma 2 | `google/gemma-2-9b-it` | ✅ | 🚧 | Needs `dtype="auto"`. |
| `olmo2` | OLMo 2 | `allenai/OLMo-2-1124-7B` | ⚠️ | 🚧 | |
| `gpt_oss` | GPT-OSS | — | ✅ | 🚧 | |
| `gpt2` | GPT-2 | `openai-community/gpt2` | ✅ | 🚧 | |
| `opt` | OPT | `facebook/opt-1.3b` | ✅ | 🚧 | |

### Speculative decoding drafters

Block-propose draft models for a target decoder; see the
[speculative decoding guide](../user_guide/speculative_decoding.md) for configuration.

| Drafter | Target | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- |
| DFlash | Qwen3 | ✅ | 🚧 | |
| XPress | Qwen3 / Gemma 4 26B-A4B | ✅ | 🚧 | |
| DSpark | Qwen3 | ⚠️ | 🚧 | Not yet adapted in spyre-inference. |
| DSpark | Gemma 4 | ⚠️ | 🚧 | Not yet adapted in spyre-inference. |

Suffix decoding (`"method": "suffix"`) is also supported on the V2 runner for any
generative model above: it drafts from the request's own history and a cross-request
corpus instead of a trained drafter, so it has no row in this table. See the
[speculative decoding guide](../user_guide/speculative_decoding.md#suffix-decoding).

## Multimodal language models

### Generative models (image → text)

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| Granite Vision 4.1 | — | `ibm-granite/granite-vision-4.1-4b` | ✅ | 🚧 | |
| Mistral3 Vision / Pixtral | — | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | ✅ | 🚧 | Vision weight loading under `--load-format spyre` validated against the stock loader (GSM8K parity). |
| Gemma 4 (encoder-free + full-vision + MoE) | — | `google/gemma-4-26B-A4B-it` | ✅ | 🚧 | |
| Muse Glimmer (multimodal) | — | — | ✅ | 🚧 | |

### Generative models (audio → text)

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| Granite Speech 5.0 | — | `ibm-granite/granite-speech-5.0-2b` | ✅ | 🚧 | Needs the system libsndfile on s390x/ppc64le (see the installation guide). |

## Pooling models

Set `--runner pooling` to serve these architectures as embedding or
classification models. See
[Model runner](../user_guide/configuration.md#model-runner) for runner configuration.

### Embedding

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `bert` / `roberta` | BERT, RoBERTa | `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-MiniLM-L12-v2`, `ibm-granite/granite-embedding-125m-english`, `ibm-granite/granite-embedding-30m-english`, `sentence-transformers/all-roberta-large-v1` | ✅ | 🚧 |  |
| `xlm-roberta` | XLM-RoBERTa | `intfloat/multilingual-e5-large`, `ibm-granite/granite-embedding-278m-multilingual` | ✅ | 🚧 | |
| `modernbert` | ModernBERT | `nomic-ai/modernbert-embed-base` | ✅ | 🚧 | Confirmed on real Spyre hardware. Needs no adapter — bidirectional, no token-type unpack issue. Applies to checkpoints whose config declares the bare `ModernBertModel` architecture; a `ModernBertForMaskedLM` checkpoint (e.g. `answerdotai/ModernBERT-base` itself) instead falls through to vLLM's generic Transformers-backend path, which fails independently of Spyre. |
| `eurobert` | EuroBERT | `EuroBERT/EuroBERT-210m` | ✅ | 🚧 | No native registry entry; reached via vLLM's generic Transformers-backend fallback. Confirmed on real Spyre hardware with `--runner pooling --convert embed`. |

### Multimodal embedding

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `clip` | CLIP | `openai/clip-vit-base-patch32` | ✅ | 🚧 | |
| `siglip` | SigLIP | `google/siglip-base-patch16-224` | 🚧 | 🚧 | vLLM's native SigLIP text tower hits a device-layout (stick-alignment) error on a sliced position-id view. |
| EmbeddingGemma 2 | — | — | 🚧 | 🚧 | |

### Sequence classification

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `BertForSequenceClassification` | — | — | 🚧 | 🚧 | Classification head weights aren't moved to the Spyre device. |
| `RobertaForSequenceClassification` | — | `FacebookAI/roberta-large-mnli` | ✅ | 🚧 |  |
| `ModernBertForSequenceClassification` | — | — | 🚧 | 🚧 | Same device-placement bug as `BertForSequenceClassification`. |
| `GPT2ForSequenceClassification` | — | — | ✅ | 🚧 | Requires `enable_chunked_prefill=False` (a token-level pooling requirement). |

### Token classification

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `BertForTokenClassification` | — | `dslim/bert-base-NER` | ✅ | 🚧 |  |
| `RobertaForTokenClassification` | — | `Jean-Baptiste/roberta-large-ner-english` | ✅ | 🚧 |  |
| `ModernBertForTokenClassification` | — | — | ✅ | 🚧 | Realistic head_dim=64. |

### Reranker (cross-encoder)

| Architecture | Models | Example HF Models | Spyre Support | LoRA | Notes |
| --- | --- | --- | --- | --- | --- |
| `XLMRobertaForSequenceClassification` | — | `BAAI/bge-reranker-large`, `BAAI/bge-reranker-v2-m3` | ✅ | 🚧 | |
