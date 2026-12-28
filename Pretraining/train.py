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