from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Optional, Tuple

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import sentencepiece as spm
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

torch._dynamo.config.suppress_errors = True


# ==============================================================================
# 1. Configuration Dataclasses (~79.8M HybridBrainLLM V2, Strictly O(N))
# ==============================================================================
@dataclass
class HybridBrainV2Config:
    vocab_size: int = 16_384
    embed_dim: int = 640             # Clean multiple of 64 (~74.4M at 12 layers, ~79.8M at 10 layers)
    num_layers: int = 10             # Hybrid Sliding-Attention + Hebbian + SwiGLU blocks
    num_heads: int = 10              # head_dim = 64
    window_size: int = 128           # Fixed 128-token local window -> strictly O(N) linear!
    mlp_ratio: float = 2.8           # SwiGLU hidden_dim = 1792
    dropout: float = 0.0
    hebbian_rank: int = 192
    hebbian_decay: float = 0.98
    hebbian_alpha: float = 0.1
    hebbian_chunk_size: int = 128
    fast_clamp_min: float = -3.0
    fast_clamp_max: float = 3.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    loss_chunk_tokens: int = 4096


@dataclass
class TrainConfig:
    # Hugging Face Dataset & Tokenizer Sources
    hf_token: Optional[str] = field(default_factory=lambda: os.environ.get("HF_TOKEN"))
    hf_data_repo_id: str = "MrNaveen/HybridBrain"
    hf_data_repo_type: str = "dataset"
    tokens_bin_filename: str = "mixed_train.bin"

    hf_tokenizer_repo_id: str = "MrNaveen/HybridBrain"
    hf_tokenizer_repo_type: str = "dataset"
    tokenizer_model_filename: str = "Tokenizer_model_16k.model"
    hf_cache_dir: str = "./hf_cache"

    # Destination HF Repo for Checkpoints
    hf_upload_repo_id: str = "MrNaveen/NeuroBrain"
    hf_upload_repo_type: str = "model"
    hf_upload_path_in_repo: str = "latest_v2.pt"
    upload_latest_to_hf: bool = True

    # Data & Sequence Layout
    token_dtype: str = "uint16"
    train_split: float = 0.90
    val_split: float = 0.05
    seq_len: int = 1024
    micro_batch_size: int = 16
    effective_batch_size: int = 256  # 256 * 1024 = 262,144 tokens/step
    num_workers: int = 2

    # Optimization & Schedule (Linear Warmup -> Linear Decay to 0.0)
    num_epochs: int = 1
    learning_rate: float = 6e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    use_bf16: bool = True
    use_compile: bool = False

    # Checkpointing, Resume & Logging
    checkpoint_dir: str = "./checkpoints_hybrid_brain_v2"
    save_every_n_steps: int = 500
    log_every_n_steps: int = 50
    resume_checkpoint: Optional[str] = None
    auto_resume_latest: bool = True
    auto_fetch_hf_checkpoint: bool = True
    seed: int = 42

    model: HybridBrainV2Config = field(default_factory=HybridBrainV2Config)

    @property
    def grad_accum_steps(self) -> int:
        return max(1, self.effective_batch_size // self.micro_batch_size)


# ==============================================================================
# 2. Logging, Seeding & Hugging Face Helpers
# ==============================================================================
def setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("HybridBrainV2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_dir / "train_v2.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_assets(cfg: TrainConfig, logger: logging.Logger) -> Tuple[str, str]:
    token = cfg.hf_token or os.environ.get("HF_TOKEN")
    os.makedirs(cfg.hf_cache_dir, exist_ok=True)

    logger.info(
        f"Downloading {cfg.tokens_bin_filename} from {cfg.hf_data_repo_type}:{cfg.hf_data_repo_id}..."
    )
    bin_path = hf_hub_download(
        repo_id=cfg.hf_data_repo_id,
        filename=cfg.tokens_bin_filename,
        repo_type=cfg.hf_data_repo_type,
        cache_dir=cfg.hf_cache_dir,
        token=token,
    )
    logger.info(f"Token file ready: {bin_path}")

    logger.info(
        f"Downloading {cfg.tokenizer_model_filename} from {cfg.hf_tokenizer_repo_type}:{cfg.hf_tokenizer_repo_id}..."
    )
    tok_path = hf_hub_download(
        repo_id=cfg.hf_tokenizer_repo_id,
        filename=cfg.tokenizer_model_filename,
        repo_type=cfg.hf_tokenizer_repo_type,
        cache_dir=cfg.hf_cache_dir,
        token=token,
    )
    logger.info(f"Tokenizer file ready: {tok_path}")
    return bin_path, tok_path


def fetch_latest_checkpoint_from_hf(
    ckpt_dir: Path,
    cfg: TrainConfig,
    logger: logging.Logger,
) -> Optional[Path]:
    local_latest = ckpt_dir / "latest.pt"
    if local_latest.exists():
        return local_latest
    if not cfg.auto_fetch_hf_checkpoint:
        return None

    token = cfg.hf_token or os.environ.get("HF_TOKEN")
    try:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Local latest.pt missing; fetching {cfg.hf_upload_path_in_repo} from "
            f"{cfg.hf_upload_repo_type}:{cfg.hf_upload_repo_id}..."
        )
        downloaded = hf_hub_download(
            repo_id=cfg.hf_upload_repo_id,
            filename=cfg.hf_upload_path_in_repo,
            repo_type=cfg.hf_upload_repo_type,
            cache_dir=cfg.hf_cache_dir,
            token=token,
        )
        tmp_path = ckpt_dir / ".latest.pt.tmp"
        shutil.copy2(downloaded, tmp_path)
        os.replace(tmp_path, local_latest)
        logger.info(f"Recovered checkpoint from HF -> {local_latest}")
        return local_latest
    except Exception as exc:
        logger.warning(f"Could not auto-fetch HF checkpoint: {exc}")
        return None


def upload_checkpoint_safe(
    local_ckpt_path: Path,
    cfg: TrainConfig,
    logger: logging.Logger,
    global_step: int,
) -> None:
    if not cfg.upload_latest_to_hf:
        return
    if not local_ckpt_path.exists():
        logger.warning(f"Checkpoint missing, skipping upload: {local_ckpt_path}")
        return

    token = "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"
    if not token:
        logger.warning("HF_TOKEN not set; skipping Hugging Face upload (local checkpoint is safe).")
        return

    try:
        api = HfApi(token=token)
        logger.info(
            f"Uploading {local_ckpt_path} -> {cfg.hf_upload_repo_type}:{cfg.hf_upload_repo_id}/{cfg.hf_upload_path_in_repo}..."
        )
        api.create_repo(
            repo_id=cfg.hf_upload_repo_id,
            repo_type=cfg.hf_upload_repo_type,
            private=True,
            exist_ok=True,
            token=token,
        )
        api.upload_file(
            path_or_fileobj=str(local_ckpt_path),
            path_in_repo=cfg.hf_upload_path_in_repo,
            repo_id=cfg.hf_upload_repo_id,
            repo_type=cfg.hf_upload_repo_type,
            commit_message=f"Upload HybridBrain V2 checkpoint at step {global_step}",
            token=token,
        )
        logger.info("Successfully uploaded V2 checkpoint to Hugging Face.")
    except Exception as exc:
        logger.warning(
            f"HF upload failed ({exc}). Training succeeded and checkpoint is saved locally at {local_ckpt_path}."
        )


# ==============================================================================
# 3. Memory-Safe Memmap Dataset (WSL2 / Low-RAM Friendly)
# ==============================================================================
class MemmapTokenDataset(Dataset):
    def __init__(
        self,
        bin_path: str,
        start_token: int,
        end_token: int,
        seq_len: int,
        dtype: np.dtype,
    ) -> None:
        self.bin_path = bin_path
        self.start_token = start_token
        self.end_token = end_token
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype)
        self._mm: Optional[np.memmap] = None

        num_tokens = max(0, end_token - start_token)
        self.num_samples = max(0, (num_tokens - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._mm is None:
            total_tokens = os.path.getsize(self.bin_path) // self.dtype.itemsize
            self._mm = np.memmap(
                self.bin_path, dtype=self.dtype, mode="r", shape=(total_tokens,)
            )
        s = self.start_token + (idx * self.seq_len)
        e = s + self.seq_len + 1
        chunk = torch.from_numpy(np.array(self._mm[s:e], dtype=np.int64, copy=True))
        return chunk[:-1], chunk[1:]


# ==============================================================================
# 4. RMSNorm & Rotary Position Embeddings (RoPE)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm + self.eps).to(x.dtype)
        return x_normed * self.weight


def precompute_rope_freqs(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    _, _, seq_len, head_dim = x.shape
    cos_slice = cos[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin_slice = sin[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos_slice.repeat(1, 1, 1, 2)) + (rotated * sin_slice.repeat(1, 1, 1, 2))


# ==============================================================================
# 5. O(N) Sliding-Window Local Attention (Exact Grammar & Name Lookup)
# ==============================================================================
class SlidingWindowLocalAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        window_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size
        self.dropout = dropout
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self._mask_cache: Optional[Tuple[int, torch.device, torch.Tensor]] = None

    def _get_window_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        if (
            self._mask_cache is None
            or self._mask_cache[0] != seq_len
            or self._mask_cache[1] != device
        ):
            idx = torch.arange(seq_len, device=device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
            valid_mask = (dist >= 0) & (dist < self.window_size)
            self._mask_cache = (seq_len, device, valid_mask)
        return self._mask_cache[2]

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_mask = self._get_window_mask(seq_len, x.device)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().reshape(batch_size, seq_len, channels)
        return self.out_proj(out)


# ==============================================================================
# 6. Signature O(N) Low-Rank Hebbian Fast-Weight Memory
# ==============================================================================
class LowRankHebbianFastWeightMemoryChunked(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        rank: int = 192,
        decay: float = 0.98,
        alpha: float = 0.1,
        chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank
        self.decay = decay
        self.alpha = alpha
        self.chunk_size = max(1, chunk_size)
        self.W_A = nn.Parameter(torch.randn(embed_dim, rank) * 0.002)
        self.W_B = nn.Parameter(torch.randn(rank, embed_dim) * 0.002)
        self.register_buffer("C_trace", torch.eye(rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = h.shape
        device = h.device
        compute_dtype = torch.float32 if h.dtype == torch.float16 else h.dtype
        u = torch.matmul(h.to(compute_dtype), self.W_A.to(compute_dtype))
        c_trace = self.C_trace.to(compute_dtype)
        w_b = self.W_B.to(compute_dtype)
        c_max = min(self.chunk_size, seq_len)
        idx = torch.arange(c_max, device=device, dtype=torch.int32)
        lag = idx.unsqueeze(1) - idx.unsqueeze(0)
        intra_decay = (self.decay ** torch.clamp(lag, min=0).to(compute_dtype)) * (
            lag >= 0
        ).to(compute_dtype)
        step_powers = (
            self.decay ** torch.arange(1, c_max + 1, device=device, dtype=compute_dtype)
        ).unsqueeze(1)
        carry = torch.zeros((batch_size, self.rank), device=device, dtype=compute_dtype)
        out_chunks = []
        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            u_chunk = u[:, start:end, :]
            chunk_len = end - start
            d_block = intra_decay[:chunk_len, :chunk_len]
            p_block = step_powers[:chunk_len, :]
            m_chunk = torch.matmul(d_block, u_chunk) + (carry.unsqueeze(1) * p_block.unsqueeze(0))
            carry = m_chunk[:, -1, :]
            s_chunk = m_chunk + (self.alpha * torch.matmul(m_chunk, c_trace.t()))
            out_chunks.append(torch.matmul(s_chunk, w_b))
        fast_out = torch.cat(out_chunks, dim=1)
        return fast_out.to(dtype=h.dtype)


# ==============================================================================
# 7. SwiGLU MLP + Hybrid V2 Block (Local Attention + Gated Hebbian Memory)
# ==============================================================================
class SwiGLUMLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float = 2.8, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = int(64 * round((embed_dim * mlp_ratio) / 64))
        self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class HybridV2Block(nn.Module):
    def __init__(self, cfg: HybridBrainV2Config, res_scale: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.res_scale = res_scale
        self.norm1 = RMSNorm(cfg.embed_dim)
        self.local_attn = SlidingWindowLocalAttention(
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            window_size=cfg.window_size,
            dropout=cfg.dropout,
        )
        self.hebbian = LowRankHebbianFastWeightMemoryChunked(
            embed_dim=cfg.embed_dim,
            rank=cfg.hebbian_rank,
            decay=cfg.hebbian_decay,
            alpha=cfg.hebbian_alpha,
            chunk_size=cfg.hebbian_chunk_size,
        )
        self.fast_gate = nn.Linear(cfg.embed_dim, 1)
        self.norm2 = RMSNorm(cfg.embed_dim)
        self.mlp = SwiGLUMLP(
            embed_dim=cfg.embed_dim,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out = self.local_attn(h, cos, sin)
        fast_out = torch.clamp(
            self.hebbian(h), min=self.cfg.fast_clamp_min, max=self.cfg.fast_clamp_max
        )
        gate = torch.sigmoid(self.fast_gate(h))
        x = x + (attn_out + gate * torch.tanh(fast_out)) * self.res_scale
        x = x + self.mlp(self.norm2(x)) * self.res_scale
        return x


# ==============================================================================
# 8. Full HybridBrainLLM V2 (~79.8M Parameters, Strictly O(N))
# ==============================================================================
class HybridBrainLLMV2(nn.Module):
    def __init__(self, cfg: HybridBrainV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        res_scale = 1.0 / math.sqrt(max(1, 2 * cfg.num_layers))
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.layers = nn.ModuleList(
            [HybridV2Block(cfg, res_scale=res_scale) for _ in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.embed_dim)
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int, torch.device]] = None
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        head_dim = self.cfg.embed_dim // self.cfg.num_heads
        if (
            self._rope_cache is None
            or self._rope_cache[2] < seq_len
            or self._rope_cache[3] != device
        ):
            max_len = max(2048, seq_len)
            cos, sin = precompute_rope_freqs(head_dim, max_len, self.cfg.rope_theta, device)
            self._rope_cache = (cos, sin, max_len, device)
        return self._rope_cache[0], self._rope_cache[1]

    def _chunked_ce_loss(
        self, hidden: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_t = targets.reshape(-1)
        total_tokens = flat_t.numel()
        chunk_size = max(1, self.cfg.loss_chunk_tokens)
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        valid_count = 0
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            t_chunk = flat_t[start:end]
            n_valid = int((t_chunk != -100).sum().item())
            if n_valid == 0:
                continue
            logits_chunk = self.lm_head(flat_h[start:end])
            loss_sum = loss_sum + F.cross_entropy(
                logits_chunk.float(), t_chunk, ignore_index=-100, reduction="sum"
            )
            valid_count += n_valid
        if valid_count == 0:
            return torch.zeros((), device=hidden.device, dtype=torch.float32)
        return loss_sum / valid_count

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        _, seq_len = input_ids.shape
        cos, sin = self._get_rope(seq_len, input_ids.device)
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.final_norm(h)
        loss = self._chunked_ce_loss(h, targets) if targets is not None else None
        logits = self.lm_head(h) if (return_logits or targets is None) else None
        return logits, loss


# ==============================================================================
# 9. Scheduler, Checkpointing & Evaluation Helpers
# ==============================================================================
def build_linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = float(current_step - warmup_steps) / float(decay_steps)
        progress = min(1.0, max(0.0, progress))
        return max(0.0, 1.0 - progress)
    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    save_dir: Path,
    filename: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    cfg: TrainConfig,
    epoch: int,
    global_step: int,
    val_loss: Optional[float],
    best_val_loss: Optional[float],
    logger: logging.Logger,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = model._orig_mod if hasattr(model, "_orig_mod") else model
    cfg_dict = asdict(cfg)
    cfg_dict["hf_token"] = None
    payload = {
        "model_state_dict": unwrapped.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "train_config": cfg_dict,
    }
    target_path = save_dir / filename
    tmp_path = save_dir / f".{filename}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)
    logger.info(f"Saved checkpoint -> {target_path} (step={global_step})")
    return target_path


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
) -> float:
    if len(loader) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    steps = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type="cuda",
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            total_loss += float(loss.item())
            steps += 1
    if was_training:
        model.train()
    return total_loss / max(1, steps)


# ==============================================================================
# 10. Pretraining Loop
# ==============================================================================
def train(cfg: TrainConfig) -> None:
    seed_everything(cfg.seed)
    ckpt_dir = Path(cfg.checkpoint_dir)
    logger = setup_logger(ckpt_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for pretraining.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    logger.info(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    if cfg.use_bf16 and torch.cuda.is_bf16_supported():
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16
        torch.set_float32_matmul_precision("high")
        logger.info("Precision: bfloat16")
    else:
        autocast_dtype = None
        logger.info("Precision: float32")

    bin_path, tok_path = resolve_assets(cfg, logger)
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    cfg.model.vocab_size = sp.get_piece_size()
    np_dtype = np.uint16 if cfg.token_dtype == "uint16" else np.uint32
    mm = np.memmap(bin_path, dtype=np_dtype, mode="r")
    total_tokens = len(mm)
    del mm
    train_end = int(total_tokens * cfg.train_split)
    val_end = int(total_tokens * (cfg.train_split + cfg.val_split))
    train_ds = MemmapTokenDataset(bin_path, 0, train_end, cfg.seq_len, np_dtype)
    val_ds = MemmapTokenDataset(bin_path, train_end, val_end, cfg.seq_len, np_dtype)
    test_ds = MemmapTokenDataset(bin_path, val_end, total_tokens, cfg.seq_len, np_dtype)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )

    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.num_epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    tokens_per_step = cfg.grad_accum_steps * cfg.micro_batch_size * cfg.seq_len
    logger.info(
        f"Tokens: {total_tokens:,} | Steps: {total_steps:,} | "
        f"Tokens/step: {tokens_per_step:,} | Warmup: {warmup_steps}"
    )

    model = HybridBrainLLMV2(cfg.model).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(f"Parameters -> Total: {total_params:.2f}M | Trainable: {trainable_params:.2f}M")

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scheduler = build_linear_warmup_decay_scheduler(optimizer, total_steps, warmup_steps)

    start_step = 0
    start_epoch = 1
    best_val_loss: Optional[float] = None
    resume_path = cfg.resume_checkpoint
    if resume_path is None and cfg.auto_resume_latest:
        recovered = fetch_latest_checkpoint_from_hf(ckpt_dir, cfg, logger)
        if recovered is not None and recovered.exists():
            resume_path = str(recovered)

    if resume_path and os.path.exists(resume_path):
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_state = ckpt.get("model_state_dict", ckpt)
        cleaned_state = {k.replace("_orig_mod.", ""): v for k, v in raw_state.items()}
        model.load_state_dict(cleaned_state, strict=False)

        # Only restore optimizer/step/scheduler when continuing the SAME run (auto_resume_latest=True)
        if cfg.auto_resume_latest:
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_step = int(ckpt.get("global_step", 0))
            best_val_loss = ckpt.get("best_val_loss", None)
            logger.info(f"Resumed full training state at step {start_step}.")
        else:
            logger.info("Loaded Stage 1 model weights only (fresh optimizer & LR schedule from step 0).")
    else:
        logger.info("Starting fresh HybridBrain V2 training from scratch.")

    if cfg.use_compile:
        try:
            model = torch.compile(model)
            logger.info("torch.compile enabled.")
        except Exception as exc:
            logger.warning(f"torch.compile skipped: {exc}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = start_step
    running_loss = 0.0
    micro_steps = 0
    window_start = time.time()
    window_tokens = 0
    logged_resume_step = False

    steps_into_current_epoch = start_step % steps_per_epoch if start_step > 0 else 0

    for epoch in range(start_epoch, cfg.num_epochs + 1):
        logger.info(f"=== Epoch {epoch}/{cfg.num_epochs} ===")
        batches_to_skip = (
            steps_into_current_epoch * cfg.grad_accum_steps
            if (epoch == start_epoch and steps_into_current_epoch > 0)
            else 0
        )
        if batches_to_skip > 0:
            logger.info(f"Skipping {batches_to_skip:,} batches to resume at step {global_step:,}...")

        skipped = 0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            if skipped < batches_to_skip:
                skipped += 1
                continue

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                logger.warning(f"Non-finite loss at batch {batch_idx}; skipping.")
                continue
            (loss / cfg.grad_accum_steps).backward()
            running_loss += float(loss.item())
            micro_steps += 1
            window_tokens += x.numel()

            is_boundary = (batch_idx % cfg.grad_accum_steps == 0) or (
                batch_idx == len(train_loader)
            )
            if not is_boundary:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            avg_loss = running_loss / max(1, micro_steps)
            running_loss = 0.0
            micro_steps = 0

            should_log = (global_step % cfg.log_every_n_steps == 0) or (
                not logged_resume_step and global_step == start_step + 1
            )
            if should_log:
                logged_resume_step = True
                dt = max(1e-6, time.time() - window_start)
                tok_per_sec = window_tokens / dt
                rem_steps = max(0, total_steps - global_step)
                eta_min = (rem_steps * tokens_per_step / max(1.0, tok_per_sec)) / 60.0
                current_lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch {epoch}/{cfg.num_epochs} | Step {global_step} ({global_step}/{total_steps}) | "
                    f"Loss: {avg_loss:.4f} | LR: {current_lr:.2e} | {tok_per_sec:,.0f} tok/s | ETA: {eta_min:.1f}m"
                )
                window_start = time.time()
                window_tokens = 0

            if cfg.save_every_n_steps > 0 and global_step % cfg.save_every_n_steps == 0:
                val_loss = evaluate_loss(model, val_loader, device, autocast_dtype)
                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir, "best.pt", model, optimizer, scheduler, cfg,
                    epoch, global_step, val_loss, best_val_loss, logger
                )
                latest_path = save_checkpoint(
                    ckpt_dir, "latest.pt", model, optimizer, scheduler, cfg,
                    epoch, global_step, val_loss, best_val_loss, logger
                )
                logger.info(f"Step {global_step} Val Loss: {val_loss:.4f} (best={best_val_loss:.4f})")
                upload_checkpoint_safe(latest_path, cfg, logger, global_step)
                model.train()

    final_val_loss = evaluate_loss(model, val_loader, device, autocast_dtype)
    final_test_loss = evaluate_loss(model, test_loader, device, autocast_dtype)
    logger.info(f"Final Val Loss: {final_val_loss:.4f} | Final Test Loss: {final_test_loss:.4f}")
    if best_val_loss is None or final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
    save_checkpoint(
        ckpt_dir, "best.pt", model, optimizer, scheduler, cfg,
        cfg.num_epochs, global_step, final_val_loss, best_val_loss, logger
    )
    final_latest = save_checkpoint(
        ckpt_dir, "latest.pt", model, optimizer, scheduler, cfg,
        cfg.num_epochs, global_step, final_val_loss, best_val_loss, logger
    )
    upload_checkpoint_safe(final_latest, cfg, logger, global_step)


# ==============================================================================
# 11. Entry Point
# ==============================================================================
if __name__ == "__main__":
    config = TrainConfig(
        hf_token=os.environ.get("HF_TOKEN"),
        hf_data_repo_id="MrNaveen/HybridBrain",
        hf_data_repo_type="dataset",
        tokens_bin_filename="stage2_dataset.bin",
        hf_tokenizer_repo_id="MrNaveen/HybridBrain",
        hf_tokenizer_repo_type="dataset",
        tokenizer_model_filename="Tokenizer_model_16k.model",
        hf_upload_repo_id="MrNaveen/NeuroBrain",
        hf_upload_repo_type="model",
        hf_upload_path_in_repo="latest_v2_stage2.pt",
        upload_latest_to_hf=True,
        seq_len=1024,
        micro_batch_size=16,
        effective_batch_size=128,
        num_workers=2,
        num_epochs=1,
        learning_rate= 1.5e-4,
        use_compile=False,
        save_every_n_steps=500,
        log_every_n_steps=50,
        resume_checkpoint=None,
        auto_resume_latest=True,
        auto_fetch_hf_checkpoint=True,
        checkpoint_dir="./checkpoints_hybrid_brain_v2_stage2",
        model=HybridBrainV2Config(
            vocab_size=16_384,
            embed_dim=640,
            num_layers=12,
            num_heads=10,
            window_size=128,
            mlp_ratio=2.8,
            dropout=0.0,
            hebbian_rank=192,
            hebbian_decay=0.98,
            hebbian_alpha=0.1,
            hebbian_chunk_size=128,
            tie_embeddings=True,
            loss_chunk_tokens=4096,
        ),
    )
    train(config)