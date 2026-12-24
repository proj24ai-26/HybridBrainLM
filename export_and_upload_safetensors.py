import json
import os
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file
import torch

# ==============================================================================
# Configuration
# ==============================================================================
HF_TOKEN = os.environ.get("HF_TOKEN")  # Make sure HF_TOKEN is set in your environment!
MODEL_REPO_ID = "MrNaveen/NeuroBrain"
DATA_REPO_ID = "MrNaveen/HybridBrain"
CKPT_FILENAME = "latest_ppo_v2.pt"
TOK_FILENAME = "Tokenizer_model_16k.model"

if not HF_TOKEN:
    raise RuntimeError("Please set your HF_TOKEN environment variable first: os.environ['HF_TOKEN'] = 'hf_...'")

# ==============================================================================
# 1. Download latest_ppo_v2.pt & Tokenizer_model_16k.model
# ==============================================================================
print(f"Downloading {CKPT_FILENAME} from {MODEL_REPO_ID}...")
ckpt_path = hf_hub_download(
    repo_id=MODEL_REPO_ID,
    filename=CKPT_FILENAME,
    repo_type="model",
    token=HF_TOKEN,
)

print(f"Downloading {TOK_FILENAME} from {DATA_REPO_ID}...")
tok_path = hf_hub_download(
    repo_id=DATA_REPO_ID,
    filename=TOK_FILENAME,
    repo_type="dataset",
    token=HF_TOKEN,
)

# ==============================================================================
# 2. Convert Weights to Clean ~149 MB bfloat16 model.safetensors
# ==============================================================================
print("Extracting model weights and converting to bfloat16 safetensors...")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
raw_state = ckpt.get("model_state_dict", ckpt)

clean_weights = {
    k.replace("_orig_mod.", ""): v.to(torch.bfloat16).contiguous()
    for k, v in raw_state.items()
}

# Remove tied duplicate lm_head.weight (safetensors forbids shared memory pointers)
if "lm_head.weight" in clean_weights and "embed.weight" in clean_weights:
    del clean_weights["lm_head.weight"]

os.makedirs("./hf_release", exist_ok=True)
safetensors_path = "./hf_release/model.safetensors"
config_path = "./hf_release/config.json"

save_file(
    clean_weights,
    safetensors_path,
    metadata={"format": "pt", "architecture": "NeuroBrainV2", "parameters": "74.41M"},
)

config = {
    "architectures": ["NeuroBrainForCausalLM"],
    "model_type": "neurobrain",
    "vocab_size": 16384,
    "embed_dim": 640,
    "num_layers": 12,
    "num_heads": 10,
    "window_size": 128,
    "mlp_ratio": 2.8,
    "dropout": 0.0,
    "hebbian_rank": 192,
    "hebbian_decay": 0.98,
    "hebbian_alpha": 0.1,
    "hebbian_chunk_size": 128,
    "fast_clamp_min": -3.0,
    "fast_clamp_max": 3.0,
    "rope_theta": 10000.0,
    "tie_embeddings": True,
    "torch_dtype": "bfloat16",
}
with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

size_mb = os.path.getsize(safetensors_path) / (1024 * 1024)
print(f"Saved {safetensors_path} ({size_mb:.1f} MB) and {config_path}")

# ==============================================================================
# 3. Upload model.safetensors, config.json & Tokenizer Back to Hugging Face
# ==============================================================================
api = HfApi(token=HF_TOKEN)
files_to_upload = [
    (safetensors_path, "model.safetensors"),
    (config_path, "config.json"),
    (tok_path, "Tokenizer_model_16k.model"),
]

for local_file, repo_file in files_to_upload:
    print(f"Uploading {repo_file} -> MrNaveen/NeuroBrain-instruct-70M-V2/{repo_file}...")
    api.upload_file(
        path_or_fileobj=local_file,
        path_in_repo=repo_file,
        repo_id="MrNaveen/NeuroBrain-PPO-70M",
        repo_type="model",
        commit_message=f"Publish NeuroBrain V2 release artifact: {repo_file}",
        token=HF_TOKEN,
    )

print(f"\nDone! Your clean release files are now live at https://huggingface.co/MrNaveen/NeuroBrain-PPO-70M")
