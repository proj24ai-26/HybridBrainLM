from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from datasets import load_dataset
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
# 1. Configuration Dataclasses (HybridBrainLLMV2 SFT, Config-Driven)
# ==============================================================================
@dataclass
class HybridBrainV2Config:
    vocab_size: int = 16_384
    embed_dim: int = 640
    num_layers: int = 12
    num_heads: int = 10
    window_size: int = 128
    mlp_ratio: float = 2.8
    dropout: float = 0.05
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
class DatasetSourceConfig:
    # "auto" | "hf" | "json" | "jsonl" | "csv"
    source_type: str = "auto"
    path_or_repo: Union[str, List[str]] = ""
    config_name: Optional[str] = None
    split: str = "train"
    repo_type: str = "dataset"
    data_field: Optional[str] = None
    streaming: bool = False
    enabled: bool = True
    max_samples: Optional[int] = None

    # Dynamic schema mapping
    messages_columns: Tuple[str, ...] = ("messages", "conversations")
    role_key: str = "role"
    fallback_role_key: str = "from"
    content_key: str = "content"
    fallback_content_key: str = "value"
    role_map: Dict[str, str] = field(
        default_factory=lambda: {
            "assistant": "assistant",
            "model": "assistant",
            "gpt": "assistant",
            "bot": "assistant",
            "system": "system",
            "user": "user",
            "human": "user",
        }
    )
    instruction_columns: Tuple[str, ...] = ("instruction", "prompt")
    input_columns: Tuple[str, ...] = ("input", "context")
    output_columns: Tuple[str, ...] = ("output", "response", "completion")
    text_column: Optional[str] = None
    user_context_template: str = "{instruction}\n\nContext:\n{input}"

    # Per-dataset system prompt behavior (None inherits SFTConfig.system_prompt)
    system_prompt: Optional[str] = None
    system_prompt_mode: str = "if_missing"  # "if_missing" | "prepend" | "replace" | "none"
    include_system_in_loss: bool = False


@dataclass
class SFTConfig:
    # Optional global system prompt (None by default)
    system_prompt: Optional[str] = None

    # Dynamic datasets defined strictly in config
    datasets: List[DatasetSourceConfig] = field(default_factory=list)
    max_samples_per_dataset: Optional[int] = None
    val_fraction: float = 0.02

    # Dynamic formatting & filtering rules
    role_header_template: str = "\n<|{role}|>\n"
    bad_substrings: Tuple[str, ...] = ()
    filter_unk_tokens: bool = True
    pad_token_id: int = 0
    ignore_index: int = -100

    # Base Checkpoint & Tokenizer
    base_checkpoint_path: str = "./checkpoints_hybrid_brain_v2_stage2/best.pt"
    hf_token: Optional[str] = field(default_factory=lambda: os.environ.get("HF_TOKEN"))
    hf_ckpt_repo_id: str = "MrNaveen/NeuroBrain"
    hf_ckpt_repo_type: str = "model"
    hf_ckpt_filename: str = "latest_v2_stage2.pt"
    allow_hf_base_fallback: bool = True
    auto_fetch_hf_checkpoint: bool = False

    hf_tokenizer_repo_id: str = "MrNaveen/HybridBrain"
    hf_tokenizer_repo_type: str = "dataset"
    tokenizer_model_filename: str = "Tokenizer_model_16k.model"
    tokenizer_local_path: Optional[str] = None
    hf_cache_dir: str = "./hf_cache"

    # Destination HF Repo for SFT Checkpoints
    hf_upload_repo_id: str = "MrNaveen/NeuroBrain"
    hf_upload_repo_type: str = "model"
    hf_upload_path_in_repo: str = "latest_sft_v2.pt"
    upload_latest_to_hf: bool = True

    # Sequence & Batching
    seq_len: int = 512
    micro_batch_size: int = 16
    effective_batch_size: int = 32
    num_workers: int = 2

    # Optimization & Schedule
    num_epochs: int = 3
    learning_rate: float = 8e-5
    lr_scheduler: str = "linear"  # "linear" | "cosine"
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.05
    grad_clip_norm: float = 1.0
    use_bf16: bool = True
    use_compile: bool = False

    # Checkpointing, Resume & Logging
    output_dir: str = "./checkpoints_hybrid_brain_v2_sft"
    save_every_n_steps: int = 500
    log_every_n_steps: int = 25
    resume_sft_checkpoint: Optional[str] = None
    auto_resume_latest: bool = True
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
    logger = logging.getLogger("HybridBrainV2_SFT")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_dir / "sft_v2.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _get_hf_token(cfg: SFTConfig) -> Optional[str]:
    return cfg.hf_token or os.environ.get("HF_TOKEN")


def resolve_tokenizer(cfg: SFTConfig, logger: logging.Logger) -> str:
    if cfg.tokenizer_local_path and os.path.exists(cfg.tokenizer_local_path):
        logger.info(f"Using local tokenizer: {cfg.tokenizer_local_path}")
        return cfg.tokenizer_local_path
    token = _get_hf_token(cfg)
    os.makedirs(cfg.hf_cache_dir, exist_ok=True)
    tok_path = hf_hub_download(
        repo_id=cfg.hf_tokenizer_repo_id,
        filename=cfg.tokenizer_model_filename,
        repo_type=cfg.hf_tokenizer_repo_type,
        cache_dir=cfg.hf_cache_dir,
        token=token,
    )
    logger.info(f"Tokenizer ready: {tok_path}")
    return tok_path


def resolve_base_checkpoint(cfg: SFTConfig, logger: logging.Logger) -> str:
    if cfg.base_checkpoint_path and os.path.exists(cfg.base_checkpoint_path):
        logger.info(f"Using base checkpoint: {cfg.base_checkpoint_path}")
        return cfg.base_checkpoint_path
    if cfg.allow_hf_base_fallback:
        token = _get_hf_token(cfg)
        os.makedirs(cfg.hf_cache_dir, exist_ok=True)
        path = hf_hub_download(
            repo_id=cfg.hf_ckpt_repo_id,
            filename=cfg.hf_ckpt_filename,
            repo_type=cfg.hf_ckpt_repo_type,
            cache_dir=cfg.hf_cache_dir,
            token=token,
        )
        logger.info(f"Downloaded fallback base checkpoint: {path}")
        return path
    raise FileNotFoundError(
        f"Base checkpoint not found at '{cfg.base_checkpoint_path}' "
        "and allow_hf_base_fallback=False."
    )


def fetch_latest_sft_checkpoint_from_hf(
    out_dir: Path, cfg: SFTConfig, logger: logging.Logger
) -> Optional[Path]:
    local_latest = out_dir / "latest_sft.pt"
    if local_latest.exists():
        return local_latest
    if not cfg.auto_fetch_hf_checkpoint:
        return None
    token = _get_hf_token(cfg)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=cfg.hf_upload_repo_id,
            filename=cfg.hf_upload_path_in_repo,
            repo_type=cfg.hf_upload_repo_type,
            cache_dir=cfg.hf_cache_dir,
            token=token,
        )
        tmp_path = out_dir / ".latest_sft.pt.tmp"
        shutil.copy2(downloaded, tmp_path)
        os.replace(tmp_path, local_latest)
        logger.info(f"Recovered SFT checkpoint from HF -> {local_latest}")
        return local_latest
    except Exception as exc:
        logger.warning(f"Could not auto-fetch HF SFT checkpoint: {exc}")
        return None


def upload_checkpoint_safe(
    local_ckpt_path: Path, cfg: SFTConfig, logger: logging.Logger, global_step: int
) -> None:
    if not cfg.upload_latest_to_hf or not local_ckpt_path.exists():
        return
    token = _get_hf_token(cfg)
    if not token:
        logger.warning("HF_TOKEN not set; skipping HF SFT upload (local checkpoint is safe).")
        return
    try:
        api = HfApi(token=token)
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
            commit_message=f"Upload HybridBrain V2 SFT checkpoint at step {global_step}",
            token=token,
        )
        logger.info(
            f"Uploaded SFT checkpoint -> {cfg.hf_upload_repo_id}/{cfg.hf_upload_path_in_repo}"
        )
    except Exception as exc:
        logger.warning(
            f"HF SFT upload failed ({exc}); local checkpoint is safe at {local_ckpt_path}."
        )


# ==============================================================================
# 3. Model Architecture (HybridBrainLLMV2, Same as Pretraining)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(norm + self.eps).to(x.dtype)) * self.weight


def precompute_rope_freqs(
    dim: int, max_seq_len: int, theta: float = 10000.0, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    _, _, seq_len, head_dim = x.shape
    cos_slice = cos[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin_slice = sin[:seq_len, :].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos_slice.repeat(1, 1, 1, 2)) + (rotated * sin_slice.repeat(1, 1, 1, 2))


class SlidingWindowLocalAttention(nn.Module):
    def __init__(
        self, embed_dim: int, num_heads: int, window_size: int = 128, dropout: float = 0.0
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

    def _get_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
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
            m_chunk = torch.matmul(intra_decay[:chunk_len, :chunk_len], u_chunk) + (
                carry.unsqueeze(1) * step_powers[:chunk_len, :].unsqueeze(0)
            )
            carry = m_chunk[:, -1, :]
            s_chunk = m_chunk + (self.alpha * torch.matmul(m_chunk, c_trace.t()))
            out_chunks.append(torch.matmul(s_chunk, w_b))
        return torch.cat(out_chunks, dim=1).to(dtype=h.dtype)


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
            cfg.embed_dim, cfg.num_heads, cfg.window_size, cfg.dropout
        )
        self.hebbian = LowRankHebbianFastWeightMemoryChunked(
            cfg.embed_dim,
            cfg.hebbian_rank,
            cfg.hebbian_decay,
            cfg.hebbian_alpha,
            cfg.hebbian_chunk_size,
        )
        self.fast_gate = nn.Linear(cfg.embed_dim, 1)
        self.norm2 = RMSNorm(cfg.embed_dim)
        self.mlp = SwiGLUMLP(cfg.embed_dim, cfg.mlp_ratio, cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out = self.local_attn(h, cos, sin)
        fast_out = torch.clamp(
            self.hebbian(h), min=self.cfg.fast_clamp_min, max=self.cfg.fast_clamp_max
        )
        gate = torch.sigmoid(self.fast_gate(h))
        x = x + (attn_out + gate * torch.tanh(fast_out)) * self.res_scale
        x = x + self.mlp(self.norm2(x)) * self.res_scale
        return x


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

    def _chunked_ce_loss(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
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
# 4. Dynamic Dataset Loading, System Prompt Injection & Masked Encoding
# ==============================================================================
def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _infer_source_type(src: DatasetSourceConfig) -> str:
    stype = (src.source_type or "auto").lower().strip()
    if stype != "auto":
        return stype
    first_path = src.path_or_repo[0] if isinstance(src.path_or_repo, list) else src.path_or_repo
    lower = str(first_path).lower()
    if lower.endswith(".jsonl") or ".jsonl." in lower:
        return "jsonl"
    if lower.endswith(".json") or ".json." in lower:
        return "json"
    if lower.endswith(".csv") or ".csv." in lower:
        return "csv"
    return "hf"


def _load_single_source(src: DatasetSourceConfig, cfg: SFTConfig) -> Any:
    stype = _infer_source_type(src)
    token = _get_hf_token(cfg)
    common_kwargs: Dict[str, Any] = {
        "split": src.split,
        "cache_dir": cfg.hf_cache_dir,
        "streaming": src.streaming,
    }
    if stype == "hf":
        return load_dataset(
            src.path_or_repo,
            name=src.config_name,
            token=token,
            **common_kwargs,
        )
    if stype in ("json", "jsonl"):
        builder_kwargs: Dict[str, Any] = {"data_files": src.path_or_repo}
        if src.data_field:
            builder_kwargs["field"] = src.data_field
        return load_dataset("json", **builder_kwargs, **common_kwargs)
    if stype == "csv":
        return load_dataset("csv", data_files=src.path_or_repo, **common_kwargs)
    raise ValueError(f"Unsupported dataset source_type '{src.source_type}'.")


def _first_non_empty(row: Dict[str, Any], columns: Tuple[str, ...]) -> str:
    for col in columns:
        if col in row:
            text = _clean_text(row[col])
            if text:
                return text
    return ""


def _normalize_turns(row: Dict[str, Any], src: DatasetSourceConfig) -> List[Tuple[str, str]]:
    if src.text_column and src.text_column in row:
        text = _clean_text(row[src.text_column])
        if text:
            return [("assistant", text)]

    msgs: Any = None
    for col in src.messages_columns:
        if col in row and isinstance(row[col], list) and row[col]:
            msgs = row[col]
            break

    if msgs is not None:
        turns: List[Tuple[str, str]] = []
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            raw_role = _clean_text(msg.get(src.role_key) or msg.get(src.fallback_role_key) or "user").lower()
            role = src.role_map.get(raw_role, raw_role)
            content = _clean_text(msg.get(src.content_key) or msg.get(src.fallback_content_key))
            if content:
                turns.append((role, content))
        if turns:
            return turns

    instruction = _first_non_empty(row, src.instruction_columns)
    inp = _first_non_empty(row, src.input_columns)
    output = _first_non_empty(row, src.output_columns)
    if instruction and output:
        user_text = (
            src.user_context_template.format(instruction=instruction, input=inp)
            if inp
            else instruction
        )
        return [("user", user_text), ("assistant", output)]
    return []


def _apply_system_prompt(
    turns: List[Tuple[str, str]],
    src: DatasetSourceConfig,
    cfg: SFTConfig,
) -> List[Tuple[str, str]]:
    mode = (src.system_prompt_mode or "if_missing").lower().strip()
    if mode == "none":
        return turns

    prompt = src.system_prompt if src.system_prompt is not None else cfg.system_prompt
    system_text = _clean_text(prompt)
    if not system_text:
        return turns

    has_system = any(role == "system" for role, _ in turns)
    if mode == "if_missing":
        return turns if has_system else [("system", system_text)] + turns
    if mode == "prepend":
        return [("system", system_text)] + turns
    if mode == "replace":
        non_system = [(role, text) for role, text in turns if role != "system"]
        return [("system", system_text)] + non_system
    raise ValueError(f"Unsupported system_prompt_mode '{src.system_prompt_mode}'.")


def collect_sft_examples(
    cfg: SFTConfig, logger: logging.Logger
) -> List[Tuple[List[Tuple[str, str]], bool]]:
    enabled_sources = [s for s in cfg.datasets if s.enabled and s.path_or_repo]
    if not enabled_sources:
        raise ValueError("No enabled datasets found in SFTConfig.datasets.")

    examples: List[Tuple[List[Tuple[str, str]], bool]] = []
    for src in enabled_sources:
        limit = src.max_samples if src.max_samples is not None else cfg.max_samples_per_dataset
        try:
            ds = _load_single_source(src, cfg)
            count = 0
            for row in ds:
                turns = _normalize_turns(row, src)
                if not turns or not any(role == "assistant" for role, _ in turns):
                    continue
                turns = _apply_system_prompt(turns, src, cfg)
                examples.append((turns, src.include_system_in_loss))
                count += 1
                if limit is not None and count >= limit:
                    break
            logger.info(
                f"Loaded {count:,} examples from {src.path_or_repo} "
                f"(type={_infer_source_type(src)}, split={src.split})"
            )
        except Exception as exc:
            logger.warning(f"Failed loading {src.path_or_repo}: {exc}")

    if not examples:
        raise RuntimeError("No SFT examples were collected from configured datasets.")
    return examples


def encode_masked_example(
    turns: List[Tuple[str, str]],
    include_system_in_loss: bool,
    sp: spm.SentencePieceProcessor,
    cfg: SFTConfig,
) -> Optional[Tuple[List[int], List[int]]]:
    eos_id = sp.eos_id() if sp.eos_id() >= 0 else 2
    unk_id = sp.unk_id()
    ignore_idx = cfg.ignore_index

    input_ids: List[int] = []
    labels: List[int] = []

    for role, text in turns:
        if cfg.bad_substrings and any(bad in text for bad in cfg.bad_substrings):
            return None
        header = cfg.role_header_template.format(role=role)
        header_ids = sp.encode(header, out_type=int)
        body_ids = sp.encode(text, out_type=int)
        if cfg.filter_unk_tokens and unk_id >= 0:
            if unk_id in header_ids or unk_id in body_ids:
                return None

        if role == "assistant":
            turn_ids = header_ids + body_ids + [eos_id]
            turn_labels = ([ignore_idx] * len(header_ids)) + body_ids + [eos_id]
        elif role == "system" and include_system_in_loss:
            turn_ids = header_ids + body_ids
            turn_labels = ([ignore_idx] * len(header_ids)) + body_ids
        else:
            turn_ids = header_ids + body_ids
            turn_labels = [ignore_idx] * len(turn_ids)

        input_ids.extend(turn_ids)
        labels.extend(turn_labels)

    if len(input_ids) < 2 or len(input_ids) > cfg.seq_len + 1:
        return None
    x = input_ids[:-1]
    y = labels[1:]
    if not any(t != ignore_idx for t in y):
        return None
    return x, y


class SFTDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[List[int], List[int]]],
        seq_len: int,
        pad_token_id: int = 0,
        ignore_index: int = -100,
    ) -> None:
        self.samples = samples
        self.seq_len = seq_len
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        pad_len = self.seq_len - len(x)
        if pad_len > 0:
            x = x + ([self.pad_token_id] * pad_len)
            y = y + ([self.ignore_index] * pad_len)
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ==============================================================================
# 5. Scheduler, Checkpointing & Evaluation Helpers
# ==============================================================================
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    schedule_type: str = "linear",
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    kind = schedule_type.lower().strip()

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(decay_steps)))
        if kind == "cosine":
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_sft_checkpoint(
    out_dir: Path,
    filename: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    cfg: SFTConfig,
    epoch: int,
    global_step: int,
    val_loss: Optional[float],
    best_val_loss: Optional[float],
    logger: logging.Logger,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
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
    target = out_dir / filename
    tmp = out_dir / f".{filename}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, target)
    logger.info(f"Saved SFT checkpoint -> {target} (step={global_step})")
    return target


@torch.no_grad()
def evaluate_sft(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    autocast_dtype: Optional[torch.dtype],
    ignore_index: int = -100,
) -> float:
    if len(loader) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type="cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None
        ):
            _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss) and (y != ignore_index).any():
            total_loss += float(loss.item())
            count += 1
    if was_training:
        model.train()
    return total_loss / max(1, count)


# ==============================================================================
# 6. SFT Training Loop
# ==============================================================================
def train_sft(cfg: SFTConfig) -> None:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.output_dir)
    logger = setup_logger(out_dir)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for SFT.")
    device = torch.device("cuda")
    logger.info(f"GPU: {torch.cuda.get_device_name(device)}")

    if cfg.use_bf16 and torch.cuda.is_bf16_supported():
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16
        torch.set_float32_matmul_precision("high")
        logger.info("Precision: bfloat16")
    else:
        autocast_dtype = None
        logger.info("Precision: float32")

    tok_path = resolve_tokenizer(cfg, logger)
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    cfg.model.vocab_size = sp.get_piece_size()

    raw_examples = collect_sft_examples(cfg, logger)
    random.Random(cfg.seed).shuffle(raw_examples)
    encoded: List[Tuple[List[int], List[int]]] = []
    for turns, include_system_in_loss in raw_examples:
        pair = encode_masked_example(turns, include_system_in_loss, sp, cfg)
        if pair is not None:
            encoded.append(pair)

    val_size = max(1, int(len(encoded) * cfg.val_fraction)) if len(encoded) > 10 else 0
    val_samples = encoded[:val_size]
    train_samples = encoded[val_size:]
    logger.info(
        f"Encoded SFT samples -> train: {len(train_samples):,}, val: {len(val_samples):,}"
    )

    train_loader = DataLoader(
        SFTDataset(train_samples, cfg.seq_len, cfg.pad_token_id, cfg.ignore_index),
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )
    val_loader = DataLoader(
        SFTDataset(val_samples, cfg.seq_len, cfg.pad_token_id, cfg.ignore_index),
        batch_size=cfg.micro_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum_steps))
    total_steps = steps_per_epoch * cfg.num_epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    base_ckpt_path = resolve_base_checkpoint(cfg, logger)
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    base_model_cfg = (base_ckpt.get("train_config") or {}).get("model") or {}
    for k in (
        "vocab_size",
        "embed_dim",
        "num_layers",
        "num_heads",
        "window_size",
        "mlp_ratio",
        "hebbian_rank",
        "hebbian_decay",
        "hebbian_alpha",
        "hebbian_chunk_size",
        "fast_clamp_min",
        "fast_clamp_max",
        "rope_theta",
        "tie_embeddings",
        "loss_chunk_tokens",
    ):
        if k in base_model_cfg:
            setattr(cfg.model, k, base_model_cfg[k])

    model = HybridBrainLLMV2(cfg.model).to(device)
    raw_state = base_ckpt.get("model_state_dict", base_ckpt)
    cleaned_state = {k.replace("_orig_mod.", ""): v for k, v in raw_state.items()}
    model.load_state_dict(cleaned_state, strict=False)
    logger.info(
        f"Loaded base weights from {base_ckpt_path} "
        f"(base_step={base_ckpt.get('global_step', 'unknown')})"
    )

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
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        schedule_type=cfg.lr_scheduler,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    start_step = 0
    start_epoch = 1
    best_val_loss: Optional[float] = None
    resume_path = cfg.resume_sft_checkpoint
    if resume_path is None and cfg.auto_resume_latest:
        recovered = fetch_latest_sft_checkpoint_from_hf(out_dir, cfg, logger)
        if recovered is not None and recovered.exists():
            resume_path = str(recovered)

    if resume_path and os.path.exists(resume_path):
        sft_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        sft_state = {
            k.replace("_orig_mod.", ""): v
            for k, v in (sft_ckpt.get("model_state_dict", sft_ckpt)).items()
        }
        model.load_state_dict(sft_state, strict=False)
        if "optimizer_state_dict" in sft_ckpt:
            optimizer.load_state_dict(sft_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in sft_ckpt:
            scheduler.load_state_dict(sft_ckpt["scheduler_state_dict"])
        start_step = int(sft_ckpt.get("global_step", 0))
        start_epoch = max(1, min(cfg.num_epochs, int(sft_ckpt.get("epoch", 1))))
        best_val_loss = sft_ckpt.get("best_val_loss", None)
        logger.info(f"Resumed SFT from {resume_path} at epoch={start_epoch}, step={start_step}")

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
    steps_into_epoch = start_step % steps_per_epoch if start_step > 0 else 0

    for epoch in range(start_epoch, cfg.num_epochs + 1):
        logger.info(f"=== SFT Epoch {epoch}/{cfg.num_epochs} ===")
        batches_to_skip = (
            steps_into_epoch * cfg.grad_accum_steps
            if (epoch == start_epoch and steps_into_epoch > 0)
            else 0
        )
        skipped = 0
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            if skipped < batches_to_skip:
                skipped += 1
                continue

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type="cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                continue

            (loss / cfg.grad_accum_steps).backward()
            running_loss += float(loss.item())
            micro_steps += 1
            window_tokens += int((y != cfg.ignore_index).sum().item())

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

            if global_step % cfg.log_every_n_steps == 0 or global_step == start_step + 1:
                dt = max(1e-6, time.time() - window_start)
                tok_per_sec = window_tokens / dt
                lr = scheduler.get_last_lr()[0]
                logger.info(
                    f"Epoch {epoch}/{cfg.num_epochs} | Step {global_step}/{total_steps} | "
                    f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | {tok_per_sec:,.0f} tok/s"
                )
                window_start = time.time()
                window_tokens = 0

            if cfg.save_every_n_steps > 0 and global_step % cfg.save_every_n_steps == 0:
                val_loss = evaluate_sft(model, val_loader, device, autocast_dtype, cfg.ignore_index)
                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                save_sft_checkpoint(
                    out_dir,
                    "best_sft.pt",
                    model,
                    optimizer,
                    scheduler,
                    cfg,
                    epoch,
                    global_step,
                    val_loss,
                    best_val_loss,
                    logger,
                )
                latest_path = save_sft_checkpoint(
                    out_dir,
                    "latest_sft.pt",
                    model,
                    optimizer,
                    scheduler,
                    cfg,
                    epoch,
                    global_step,
                    val_loss,
                    best_val_loss,
                    logger,
                )
                upload_checkpoint_safe(latest_path, cfg, logger, global_step)
                model.train()

    final_val_loss = evaluate_sft(model, val_loader, device, autocast_dtype, cfg.ignore_index)
    if best_val_loss is None or final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
    save_sft_checkpoint(
        out_dir,
        "best_sft.pt",
        model,
        optimizer,
        scheduler,
        cfg,
        cfg.num_epochs,
        global_step,
        final_val_loss,
        best_val_loss,
        logger,
    )
    final_latest = save_sft_checkpoint(
        out_dir,
        "latest_sft.pt",
        model,
        optimizer,
        scheduler,
        cfg,
        cfg.num_epochs,
        global_step,
        final_val_loss,
        best_val_loss,
        logger,
    )
    upload_checkpoint_safe(final_latest, cfg, logger, global_step)
    logger.info(
        f"SFT complete. Final Val Loss: {final_val_loss:.4f} (best={best_val_loss:.4f})"
    )


if __name__ == "__main__":
    sft_cfg = SFTConfig(
        system_prompt=None,
        datasets=[
            DatasetSourceConfig(
                source_type="hf",
                path_or_repo="yahma/alpaca-cleaned",
                split="train",
            ),
            DatasetSourceConfig(
                source_type="json",
                path_or_repo="./data/custom_sft.jsonl",
                split="train",
            ),
            DatasetSourceConfig(
                source_type="csv",
                path_or_repo="./data/custom_qa.csv",
                split="train",
                instruction_columns=("question", "prompt"),
                output_columns=("answer", "response"),
            ),
        ],
        base_checkpoint_path="./checkpoints_hybrid_brain_v2_stage2/best.pt",
        hf_token=os.environ.get("HF_TOKEN"),
        output_dir="./checkpoints_hybrid_brain_v2_sft",
        hf_upload_repo_id="MrNaveen/NeuroBrain",
        hf_upload_path_in_repo="latest_sft_v2.pt",
        upload_latest_to_hf=True,
        seq_len=512,
        micro_batch_size=16,
        effective_batch_size=32,
        num_epochs=3,
        learning_rate=8e-5,
        lr_scheduler="linear",
        use_compile=False,
        save_every_n_steps=500,
        log_every_n_steps=25,
        model=HybridBrainV2Config(dropout=0.05),
    )
    train_sft(sft_cfg)