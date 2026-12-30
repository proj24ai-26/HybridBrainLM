# HybridBrain Language Model (LM)

**HybridBrain** is a scalable, strictly $\mathcal{O}(N)$ **linear-complexity causal language model architecture** built in PyTorch. By combining **Sliding-Window Local Attention** with **Chunked Low-Rank Hebbian Fast-Weight Memory**, Rotary Position Embeddings (RoPE), RMSNorm, and SwiGLU MLPs, HybridBrain achieves linear sequence scaling across arbitrary context lengths while supporting full pretraining, Supervised Fine-Tuning (SFT), and inference out of the box.

- **Paper (Zenodo v1.0.0):** [https://doi.org/10.5281/zenodo.25792139](https://doi.org/10.5281/zenodo.25792139) (CC BY 4.0)
- **PyPI Package:** [https://pypi.org/project/hybridbrain/](https://pypi.org/project/hybridbrain/)
- **GitHub Repository:** [https://github.com/proj24ai-26/HybridBrainLM](https://github.com/proj24ai-26/HybridBrainLM)
- **Base Model:** [MrNaveen/hybridbrain-70M](https://huggingface.co/MrNaveen/hybridbrain-70M)
- **Instruct Model:** [MrNaveen/hybridbrain-Instruct-70M](https://huggingface.co/MrNaveen/hybridbrain-Instruct-70M)

---

## Architecture Overview

Traditional Transformers suffer from $\mathcal{O}(N^2)$ quadratic attention memory and compute bottlenecks as sequence length $N$ grows. HybridBrain replaces global quadratic self-attention with a dual-pathway hybrid block whose compute and memory scale strictly at $\mathcal{O}(N)$:

1. **Sliding-Window Local Attention ($\mathcal{O}(N \cdot W)$):**
   - Each token attends only to a fixed causal window of $W$ preceding tokens (`window_size=128`) equipped with **Rotary Position Embeddings (RoPE)** (`rope_theta=10000.0`).
   - Captures crisp local syntax, exact token lookup, and short-range dependencies with bounded memory.
2. **Chunked Low-Rank Hebbian Fast-Weight Memory ($\mathcal{O}(N \cdot R)$):**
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
┌───►(+)─┤ HybridBrain Block (× num_layers)                       │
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

### Default Configuration (`HybridBrainConfig`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `vocab_size` | `16384` | SentencePiece vocabulary size |
| `embed_dim` | `640` | Model hidden dimension ($D$) |
| `num_layers` | `12` | Number of hybrid HybridBrain blocks ($L$) |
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
pip install hybridbrain
```

*Requires Python 3.9+ with PyTorch (`torch`), `numpy`, `sentencepiece`, `huggingface-hub`, `safetensors`, and `datasets`.*

---

## Tokenizer & Dataset Preparation (`Tokenizers/`)

Before pretraining from scratch, raw text corpora are converted into a custom vocabulary and a memory-mapped binary token dataset using the scripts in `Tokenizers/`:

1. **Train the SentencePiece Tokenizer (`Tokenizers/Tokenize_model.py`):**
   - Trains a custom SentencePiece tokenizer model (`.model` and `.vocab`) on your raw text corpus with your chosen `vocab_size` (e.g., `16,384`).
   - Produces the `.model` file referenced by `tokenizer_model_filename` during pretraining, SFT, and inference.

2. **Encode Text into Binary Token IDs (`Tokenizers/tokenizing.py` / `tokenizing2.py`):**
   - Uses the trained SentencePiece `.model` to encode raw text datasets into contiguous arrays of token IDs (`uint16` or `uint32`) and writes them to a `.bin` file.
   - This `.bin` file is streamed directly via `np.memmap` during pretraining (`tokens_bin_filename` in `PretrainConfig`), keeping RAM usage minimal even on multi-billion-token datasets.

```bash
# Step 1: Train the SentencePiece tokenizer (.model)
python Tokenizers/Tokenize_model.py

# Step 2: Tokenize raw text corpora into a binary token file (.bin)
python Tokenizers/tokenizing.py
```

## Training

All model dimensions, training schedules, dataset sources, and checkpointing options are driven dynamically through configuration dataclasses (`HybridBrainConfig`, `PretrainConfig`, `SFTConfig`, and `DatasetSourceConfig`).

### 1. Pretraining (`train_pretrain`)

`train_pretrain` trains `HybridBrainForCausalLM` over memory-mapped binary token files (`uint16` or `uint32`), supporting gradient accumulation, `bfloat16` mixed precision, linear/cosine learning-rate schedules, automatic resume, and optional Hugging Face Hub checkpoint uploads:

```python
import os
from hybridbrain import (
    HybridBrainConfig,
    PretrainConfig,
    train_pretrain,
)

# 1. Define model architecture hyperparameters
model_cfg = HybridBrainConfig(
    vocab_size=16_384,       # Must match your SentencePiece tokenizer vocabulary size
    embed_dim=640,           # Hidden dimension size
    num_layers=12,           # Number of stacked hybrid blocks
    num_heads=10,            # Attention heads (embed_dim must be divisible by num_heads)
    window_size=128,         # Local causal sliding-window span
    mlp_ratio=2.8,           # SwiGLU hidden layer expansion multiplier
    dropout=0.05,            # Dropout rate during training
    hebbian_rank=192,        # Low-rank dimension for fast-weight associative memory
    hebbian_decay=0.98,      # Memory decay rate per token step
    hebbian_alpha=0.1,       # Associative trace scaling factor
    hebbian_chunk_size=128,  # Chunk size for parallel recurrence
    tie_embeddings=True,     # Share input embedding and output LM head weights
    max_seq_len=1024,        # Maximum sequence length
)

# 2. Configure pretraining dataset, optimization, and checkpointing
pretrain_cfg = PretrainConfig(
    hf_token=os.environ.get("HF_TOKEN"),          # Optional HF token for private repos/uploads
    hf_data_repo_id="your-username/your-dataset", # Hugging Face dataset repo containing tokenized data
    tokens_bin_filename="train_tokens.bin",       # Memory-mapped binary token file inside the repo
    hf_tokenizer_repo_id="your-username/your-tok",# Hugging Face repo containing the SentencePiece model
    tokenizer_model_filename="tokenizer.model",   # Tokenizer filename
    seq_len=1024,                                 # Training context window length
    micro_batch_size=16,                          # Per-GPU batch size per forward pass
    effective_batch_size=128,                     # Total batch size after gradient accumulation
    num_epochs=1,                                 # Number of passes over the token dataset
    learning_rate=1.5e-4,                         # Peak learning rate
    lr_scheduler="linear",                        # LR schedule: "linear" or "cosine"
    checkpoint_dir="./pretrain_checkpoints",      # Local directory to save checkpoints & logs
    save_every_n_steps=500,                       # Validation & checkpoint save interval
    log_every_n_steps=50,                         # Training metrics logging interval
    hf_upload_repo_id="your-username/your-model", # Destination HF model repo for checkpoints
    hf_upload_path_in_repo="pretrained.pt",       # Target checkpoint name in the HF repo
    upload_latest_to_hf=True,                     # Automatically push latest checkpoint to HF
    model=model_cfg,
)

# 3. Launch pretraining
train_pretrain(pretrain_cfg)
```

### 2. Supervised Fine-Tuning (`train_sft`)

`train_sft` loads a pretrained checkpoint and fine-tunes on any mix of **Hugging Face datasets**, **JSON/JSONL**, and **CSV** files defined in `SFTConfig.datasets`. Loss is computed strictly on assistant response tokens (and EOS), while user/system prompt tokens are masked out (`ignore_index=-100`).

- **Optional `system_prompt`:** Defaults to `None` globally and can be customized per dataset via `system_prompt` and `system_prompt_mode` (`"if_missing"`, `"prepend"`, `"replace"`, or `"none"`).
- **Flexible Schema Mapping:** Automatically normalizes multi-turn `messages`/`conversations` lists as well as custom `instruction`/`input`/`output` columns.

```python
import os
from hybridbrain import (
    DatasetSourceConfig,
    HybridBrainConfig,
    SFTConfig,
    train_sft,
)

# 1. Define model architecture (matches your pretrained base checkpoint)
model_cfg = HybridBrainConfig(
    vocab_size=16_384,
    embed_dim=640,
    num_layers=12,
    num_heads=10,
    window_size=128,
    mlp_ratio=2.8,
    dropout=0.05,            # Light dropout helps prevent overfitting during SFT
    hebbian_rank=192,
    hebbian_decay=0.98,
    hebbian_alpha=0.1,
    hebbian_chunk_size=128,
    tie_embeddings=True,
    max_seq_len=512,
)

# 2. Configure SFT data sources, system prompt behavior, and hyperparameters
sft_cfg = SFTConfig(
    system_prompt=None,  # Optional global system prompt (None = no system prompt injected)
    datasets=[
        # Example A: Load a dataset directly from Hugging Face Hub
        DatasetSourceConfig(
            source_type="hf",
            path_or_repo="your-username/your-sft-dataset",
            split="train",
        ),
        # Example B: Load a local JSON or JSONL file (supports messages or instruction/output keys)
        DatasetSourceConfig(
            source_type="json",
            path_or_repo="path/to/your_dataset.jsonl",
            split="train",
        ),
        # Example C: Load a local CSV file with custom column names
        DatasetSourceConfig(
            source_type="csv",
            path_or_repo="path/to/your_dataset.csv",
            split="train",
            instruction_columns=("question", "prompt"), # Columns checked for user input
            output_columns=("answer", "response"),      # Columns checked for assistant target
        ),
    ],
    base_checkpoint_path="path/to/pretrained_checkpoint.pt", # Pretrained base weights to fine-tune
    hf_token=os.environ.get("HF_TOKEN"),                    # Optional HF token for private assets
    output_dir="./sft_checkpoints",                         # Local directory for SFT checkpoints
    seq_len=512,                                            # Maximum SFT sequence length
    micro_batch_size=16,                                    # Micro-batch size per GPU step
    effective_batch_size=32,                                # Effective batch size after accumulation
    num_epochs=3,                                           # Number of SFT epochs
    learning_rate=8e-5,                                     # Lower LR recommended for fine-tuning
    lr_scheduler="linear",                                  # LR schedule: "linear" or "cosine"
    save_every_n_steps=500,                                 # Checkpoint save & eval frequency
    log_every_n_steps=25,                                   # Training progress log frequency
    model=model_cfg,
)

# 3. Launch supervised fine-tuning
train_sft(sft_cfg)
```

---

## Inference

### 1. Base Model Completion (`generate_text`)

Use `generate_text` for raw text continuation with pretrained base checkpoints:

```python
from hybridbrain import HybridBrainForCausalLM, HybridBrainTokenizer

BASE_MODEL_ID = "MrNaveen/hybridbrain-70M"

tokenizer = HybridBrainTokenizer.from_pretrained(BASE_MODEL_ID)
model = HybridBrainForCausalLM.from_pretrained(BASE_MODEL_ID)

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
from hybridbrain import HybridBrainForCausalLM, HybridBrainTokenizer

INSTRUCT_MODEL_ID = "MrNaveen/hybridbrain-Instruct-70M"

tokenizer = HybridBrainTokenizer.from_pretrained(INSTRUCT_MODEL_ID)
model = HybridBrainForCausalLM.from_pretrained(INSTRUCT_MODEL_ID)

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

- **Code & Package:** Apache License 2.0 (`LICENSE`)
- **Paper & Figures (Zenodo):** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Citation

If you use **HybridBrain** in your work, please cite the Zenodo preprint (and see [CITATION.cff](CITATION.cff) for software metadata):

```bibtex
@misc{chikile2026hybridbrain,
  author       = {Chikile, Naveen},
  title        = {HybridBrain: Linear-Time Language Modeling via Hebbian Fast-Weight Memory, Sliding-Window Attention, and SwiGLU},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25792139},
  url          = {https://doi.org/10.5281/zenodo.25792139}
}
```
