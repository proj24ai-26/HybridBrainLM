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