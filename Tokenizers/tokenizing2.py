
from array import array
import hashlib
import os
from datasets import load_dataset
import sentencepiece as spm
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

TOKENIZER_MODEL = (
    "/kaggle/input/datasets/newpy96/"
    "checkpoints-hybrid-brain-scratch/"
    "Tokenizer_model_16k.model"
)

TARGET_TOKENS = 300_000_000

# Validation percentage: approximately 5%
VAL_PERCENT = 5

SOURCES = [
    {
    "name": "Cosmopedia-v2",
    "path": "HuggingFaceTB/cosmopedia-v2",
    "config": "cosmopedia-v2",
    "text_field": "text",
    "weight": 0.50,
},
    {
        "name": "FineWeb-Edu",
        "path": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "text_field": "text",
        "weight": 0.30,
    },
    {
        "name": "SimpleStories",
        "path": "SimpleStories/SimpleStories",
        "config": None,
        "text_field": "story",
        "weight": 0.20,
    },
]

SHUFFLE_BUFFER = 10_000
SEED = 42
BATCH_SIZE = 256
FLUSH_TOKENS = 262_144
NUM_THREADS = min(8, os.cpu_count() or 4)

OUTPUT_FILE = "mixed_dataset.bin"

# ==========================================
# LOAD TOKENIZER
# ==========================================

sp = spm.SentencePieceProcessor(
    model_file=TOKENIZER_MODEL
)

BOS_ID = sp.bos_id()
EOS_ID = sp.eos_id()
PAD_ID = sp.pad_id()
VOCAB_SIZE = sp.vocab_size()

assert BOS_ID >= 0
assert EOS_ID >= 0
assert VOCAB_SIZE <= 65536

print("Tokenizer loaded")
print("Vocabulary:", VOCAB_SIZE)
print("BOS:", BOS_ID)
print("EOS:", EOS_ID)
print("PAD:", PAD_ID)
print("Threads:", NUM_THREADS)

# ==========================================
# CALCULATE SOURCE TARGETS
# ==========================================

for source in SOURCES:
    source["target"] = int(
        TARGET_TOKENS * source["weight"]
    )

# Correct rounding
SOURCES[-1]["target"] += (
    TARGET_TOKENS - sum(s["target"] for s in SOURCES)
)

for source in SOURCES:
    source["tokens"] = 0
    source["docs"] = 0
    source["exhausted"] = False

# ==========================================
# LOAD STREAMING DATASETS
# ==========================================

print("\nLoading datasets...")

for source in SOURCES:
    print("Loading:", source["name"])

    kwargs = {
        "path": source["path"],
        "split": "train",
        "streaming": True,
    }

    if source["config"] is not None:
        kwargs["name"] = source["config"]

    dataset = load_dataset(**kwargs)

    dataset = dataset.shuffle(
        seed=SEED,
        buffer_size=SHUFFLE_BUFFER,
    )

    source["iterator"] = iter(dataset)

# ==========================================
# HELPERS
# ==========================================

def source_score(source):
    remaining = max(
        0,
        source["target"] - source["tokens"]
    )

    return remaining / source["target"]


def clip_tokens(ids, remaining):
    if len(ids) <= remaining:
        return ids

    if remaining == 1:
        return [EOS_ID]

    clipped = ids[:remaining]
    clipped[-1] = EOS_ID

    return clipped


def flush_buffer(buf, file_obj):
    if buf:
        buf.tofile(file_obj)
        buf.clear()


# ==========================================
# PROCESS DATASETS
# ==========================================

print("\nStarting mixed dataset preprocessing...")

token_buffer = array("H")

total_tokens = 0
train_tokens = 0
val_tokens = 0

with open(OUTPUT_FILE, "wb") as output_file:

    progress = tqdm(
        total=TARGET_TOKENS,
        desc="Dataset tokens",
    )

    while total_tokens < TARGET_TOKENS:

        active = [
            s for s in SOURCES
            if not s["exhausted"]
            and s["tokens"] < s["target"]
        ]

        if not active:
            break

        source = max(active, key=source_score)

        batch_texts = []
        batch_splits = []

        # ======================================
        # COLLECT DOCUMENTS
        # ======================================

        while len(batch_texts) < BATCH_SIZE:

            try:
                row = next(source["iterator"])

            except StopIteration:
                source["exhausted"] = True
                break

            text = row.get(
                source["text_field"], ""
            )

            if not isinstance(text, str) or not text.strip():
                continue

            # Stable document-level validation split
            key = (
                row.get("url")
                or row.get("title")
                or text
            )

            digest = hashlib.sha256(
                str(key).encode("utf-8")
            ).digest()

            is_val = digest[0] < 13

            batch_texts.append(text)
            batch_splits.append(is_val)

        if not batch_texts:
            continue

        # ======================================
        # BATCH TOKENIZATION
        # ======================================

        encoded_batch = sp.encode(
            batch_texts,
            out_type=int,
            num_threads=NUM_THREADS,
        )

        # ======================================
        # STORE ALL TOKENS IN ONE FILE
        # ======================================

        for ids, is_val in zip(
            encoded_batch,
            batch_splits
        ):

            if not ids:
                continue

            ids = [BOS_ID] + ids + [EOS_ID]

            remaining = (
                source["target"] - source["tokens"]
            )

            if remaining <= 0:
                continue

            ids = clip_tokens(ids, remaining)

            count = len(ids)

            token_buffer.extend(ids)

            source["tokens"] += count
            source["docs"] += 1

            total_tokens += count

            if is_val:
                val_tokens += count
            else:
                train_tokens += count

            if len(token_buffer) >= FLUSH_TOKENS:
                flush_buffer(
                    token_buffer,
                    output_file
                )

            progress.update(count)

    flush_buffer(token_buffer, output_file)

    progress.close()

# ==========================================
# FINAL REPORT
# ==========================================

print("\n========== DATASET COMPLETE ==========")

print(f"Total tokens: {total_tokens:,}")
print(f"Training tokens: {train_tokens:,}")
print(f"Validation tokens: {val_tokens:,}")

print("\nDataset breakdown:")

for source in SOURCES:

    print(f"\n{source['name']}")

    print(
        f"  Target tokens: {source['target']:,}"
    )

    print(
        f"  Actual tokens: {source['tokens']:,}"
    )

    print(
        f"  Documents: {source['docs']:,}"
    )

print("\nGenerated file:")
print(OUTPUT_FILE)

print(
    f"File size: "
    f"{os.path.getsize(OUTPUT_FILE) / (1024**3):.3f} GB"
)

if total_tokens < TARGET_TOKENS:
    print("\nWARNING: Token target not reached.")
else:
    print("\nAll token targets reached!")
