# NeuroBrain LLM (`neurobrain-llm`)

**NeuroBrain** is a scalable, strictly $O(N)$ **linear-complexity causal language model architecture** built in PyTorch. By combining **Sliding-Window Local Attention** with **Chunked Low-Rank Hebbian Fast-Weight Memory**, Rotary Position Embeddings (RoPE), RMSNorm, and SwiGLU MLPs, NeuroBrain achieves linear sequence scaling across arbitrary context lengths while supporting full pretraining, Supervised Fine-Tuning (SFT), and inference out of the box.

- **PyPI Package:** [https://pypi.org/project/neurobrain-llm/](https://pypi.org/project/neurobrain-llm/)
- **Base Model:** [MrNaveen/NeuroBrain-70M](https://huggingface.co/MrNaveen/NeuroBrain-70M)
- **Instruct Model:** [MrNaveen/NeuroBrain-Instruct-70M](https://huggingface.co/MrNaveen/NeuroBrain-Instruct-70M)

---

## Architecture Overview

Traditional Transformers suffer from $O(N^2)$ quadratic attention memory and compute bottlenecks as sequence length $N$ grows. NeuroBrain replaces global quadratic self-attention with a dual-pathway hybrid block whose compute and memory scale strictly at $O(N)$:

1. **Sliding-Window Local Attention ($O(N \cdot W)$):**
   - Each token attends only to a fixed causal window of $W$ preceding tokens (`window_size=128`) equipped with **Rotary Position Embeddings (RoPE)** (`rope_theta=10000.0`).
   - Captures crisp local syntax, exact token lookup, and short-range dependencies with bounded memory.
2. **Chunked Low-Rank Hebbian Fast-Weight Memory ($O(N \cdot R)$):**
   - Runs in parallel with local attention inside every block to propagate long-range context across the entire sequence without quadratic attention matrices.
   - Projects normalized hidden states into a compact low-rank space ($R = 192$) via learned projections $W_A \in \mathbb{R}^{D \times R}$ and $W_B \in \mathbb{R}^{R \times D}$.
   - Updates an exponentially decaying associative trace ($\gamma = 0.98$, $\alpha = 0.1$) in parallel chunks (`hebbian_chunk_size=128`) with cross-chunk carry state propagation.
   - Clamps fast-weight activations (`[-3.0, 3.0]`), applies $\tanh$, and blends them into the residual stream via a learned per-token **sigmoid fast-gate**.
3. **Depth-Scaled Pre-Norm Residual Blocks & SwiGLU:**
   - Uses **RMSNorm** before both the hybrid attention/Hebbian sublayer and the **SwiGLU** feed-forward network (`mlp_ratio=2.8`, rounded to multiples of 64).
   - Residual branches are scaled by $1/\sqrt{2L}$ (where $L$ is `num_layers`) to stabilize deep training across small and large model configurations.
4. **Tied Embeddings & Chunked Cross-Entropy Loss:**
   - Supports weight tying between token embeddings and the output projection head (`tie_embeddings=True`) alongside chunked cross-entropy computation (`loss_chunk_tokens=4096`) to minimize peak logit VRAM during training.

### Architectural Flow

```text
Input Token IDs
      │
      ▼
Token Embedding (tied with LM Head)
      │
      ▼  ┌────────────────────────────────────────────────────────┐
┌───►(+)─┤ NeuroBrain Block (× num_layers)                        │
│     │  │                                                        │
│     │  │  h = RMSNorm(x)                                        │
│     │  │  ├─► Sliding-Window Local Attention + RoPE ──┐         │
│     │  │  └─► Chunked Low-Rank Hebbian Memory ──► Gate ┼─► (+)   │
│     │  │                                              (× 1/√2L) │
│     │  │  x = x + SwiGLU(RMSNorm(x)) × (1/√2L)                  │
│     └──┴────────────────────────────────────────────────────────┘
      │
      ▼
Final RMSNorm ──► Linear LM Head ──► Next-Token Logits / Chunked CE Loss
```

### Default Configuration (`NeuroBrainConfig`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `vocab_size` | `16384` | SentencePiece vocabulary size |
| `embed_dim` | `640` | Model hidden dimension ($D$) |
| `num_layers` | `12` | Number of hybrid NeuroBrain blocks ($L$) |
| `num_heads` | `10` | Number of attention heads (`head_dim = 64`) |
| `window_size` | `128` | Causal sliding-window attention span ($W$) |
| `mlp_ratio` | `2.8` | SwiGLU expansion ratio (`hidden_dim = 1792`) |
| `hebbian_rank` | `192` | Low-rank fast-weight associative memory rank ($R$) |
| `hebbian_decay` | `0.98` | Exponential decay factor ($\gamma$) for fast-weight trace |
| `hebbian_alpha` | `0.1` | Associative trace scaling factor ($\alpha$) |
| `hebbian_chunk_size` | `128` | Parallel chunk size for linear-time recurrence |
| `tie_embeddings` | `True` | Shares weights between input embeddings and LM head |
| `max_seq_len` | `512` | Default context window used during generation |

---

## Installation

```bash
pip install neurobrain-llm
```

*Requires Python 3.9+ with PyTorch (`torch`), `numpy`, `sentencepiece`, `huggingface-hub`, `safetensors`, and `datasets`.*

---

## Training

All model dimensions, training schedules, dataset sources, and checkpointing options are driven dynamically through configuration dataclasses (`NeuroBrainConfig`, `PretrainConfig`, `SFTConfig`, and `DatasetSourceConfig`).

### 1. Pretraining (`train_pretrain`)

`train_pretrain` trains `NeuroBrainForCausalLM` over memory-mapped binary token files (`uint16` or `uint32`), supporting gradient accumulation, `bfloat16` mixed precision, linear/cosine learning-rate schedules, automatic resume, and optional Hugging Face Hub checkpoint uploads:

```python
import os
from neurobrain import (
    NeuroBrainConfig,
    PretrainConfig,
    train_pretrain,
)

model_cfg = NeuroBrainConfig(
    vocab_size=16_384,
    embed_dim=640,
    num_layers=12,
    num_heads=10,
    window_size=128,
    mlp_ratio=2.8,
    dropout=0.05,
    hebbian_rank=192,
    hebbian_decay=0.98,
    hebbian_alpha=0.1,
    hebbian_chunk_size=128,
    tie_embeddings=True,
    max_seq_len=1024,
)

pretrain_cfg = PretrainConfig(
    hf_token=os.environ.get("HF_TOKEN"),
    hf_data_repo_id="MrNaveen/HybridBrain",
    tokens_bin_filename="stage2_dataset.bin",
    seq_len=1024,
    micro_batch_size=16,
    effective_batch_size=128,
    num_epochs=1,
    learning_rate=1.5e-4,
    lr_scheduler="linear",
    checkpoint_dir="./checkpoints_hybrid_brain_v2_stage2",
    save_every_n_steps=500,
    log_every_n_steps=50,
    upload_latest_to_hf=True,
    model=model_cfg,
)

train_pretrain(pretrain_cfg)
```

### 2. Supervised Fine-Tuning (`train_sft`)

`train_sft` loads a pretrained checkpoint and fine-tunes on any mix of **Hugging Face datasets**, **JSON/JSONL**, and **CSV** files defined in `SFTConfig.datasets`. Loss is computed strictly on assistant response tokens (and EOS), while user/system prompt tokens are masked out (`ignore_index=-100`).

- **Optional `system_prompt`:** Defaults to `None` globally and can be customized per dataset via `system_prompt` and `system_prompt_mode` (`"if_missing"`, `"prepend"`, `"replace"`, or `"none"`).
- **Flexible Schema Mapping:** Automatically normalizes multi-turn `messages`/`conversations` lists as well as custom `instruction`/`input`/`output` columns.

```python
import os
from neurobrain import (
    DatasetSourceConfig,
    NeuroBrainConfig,
    SFTConfig,
    train_sft,
)

model_cfg = NeuroBrainConfig(
    vocab_size=16_384,
    embed_dim=640,
    num_layers=12,
    num_heads=10,
    window_size=128,
    mlp_ratio=2.8,
    dropout=0.05,
    hebbian_rank=192,
    hebbian_decay=0.98,
    hebbian_alpha=0.1,
    hebbian_chunk_size=128,
    tie_embeddings=True,
    max_seq_len=512,
)

sft_cfg = SFTConfig(
    system_prompt=None,  # Optional global system prompt (defaults to None)
    datasets=[
        DatasetSourceConfig(
            source_type="hf",
            path_or_repo="yahma/alpaca-cleaned",
            split="train",
        ),
        DatasetSourceConfig(
            source_type="json",
            path_or_repo="./data/sft.jsonl",
            split="train",
        ),
        DatasetSourceConfig(
            source_type="csv",
            path_or_repo="./data/qa.csv",
            split="train",
            instruction_columns=("question", "prompt"),
            output_columns=("answer", "response"),
        ),
    ],
    base_checkpoint_path="./checkpoints_hybrid_brain_v2_stage2/best.pt",
    hf_token=os.environ.get("HF_TOKEN"),
    output_dir="./checkpoints_hybrid_brain_v2_sft",
    seq_len=512,
    micro_batch_size=16,
    effective_batch_size=32,
    num_epochs=3,
    learning_rate=8e-5,
    lr_scheduler="linear",
    save_every_n_steps=500,
    log_every_n_steps=25,
    model=model_cfg,
)

train_sft(sft_cfg)
```

---

## Inference

### 1. Base Model Completion (`generate_text`)

Use `generate_text` for raw text continuation with pretrained base checkpoints:

```python
from neurobrain import NeuroBrainForCausalLM, NeuroBrainTokenizer

BASE_MODEL_ID = "MrNaveen/NeuroBrain-70M"

tokenizer = NeuroBrainTokenizer.from_pretrained(BASE_MODEL_ID)
model = NeuroBrainForCausalLM.from_pretrained(BASE_MODEL_ID)

prompts = [
    "Once upon a time, in a quiet village near the river,",
    "The solar system consists of eight planets that orbit around",
    "Machine learning is a powerful technology that helps computers",
    '"Where are you going so early?" asked Maya. Rohan smiled and replied, "',
]

for idx, prompt in enumerate(prompts, start=1):
    completion = model.generate_text(
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        penalty_window=256,
    )
    print(f"\n=== Completion {idx} ===")
    print(completion)
```

### 2. Instruct / Chat Inference (`generate_reply`)

Use `generate_reply` for instruction-tuned checkpoints. It formats prompts with `<|system|>`, `<|user|>`, and `<|assistant|>` tags and stops automatically on `<|eos|>` or turn boundary markers:

```python
from neurobrain import NeuroBrainForCausalLM, NeuroBrainTokenizer

INSTRUCT_MODEL_ID = "MrNaveen/NeuroBrain-Instruct-70M"

tokenizer = NeuroBrainTokenizer.from_pretrained(INSTRUCT_MODEL_ID)
model = NeuroBrainForCausalLM.from_pretrained(INSTRUCT_MODEL_ID)

reply = model.generate_reply(
    tokenizer,
    "What is Photosynthesis?",
    system_message="You are a helpful, concise assistant.",
    max_new_tokens=160,
    temperature=0.7,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.15,
    penalty_window=256,
)
print(reply)
```

---

## License

Apache License 2.0