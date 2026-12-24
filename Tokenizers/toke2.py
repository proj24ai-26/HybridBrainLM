
import numpy as np
import sentencepiece as spm
import json
import hashlib
from datasets import load_dataset
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

TOKENIZER_MODEL = "Tokenizer_model_50k.model"

TARGET_TRAIN_TOKENS = 1_000_000_000
TARGET_VAL_TOKENS = 10_000_000

# Validation is approximately 5% of documents.
# This gives enough validation documents to reach
# the 1% validation-token target.

SOURCES = [
    {
        "name": "FineWeb-Edu",
        "path": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "text_field": "text",
        "weight": 0.50,
    },
    {
        "name": "SimpleStories",
        "path": "SimpleStories/SimpleStories",
        "config": None,
        "text_field": "story",
        "weight": 0.20,
    },
    {
        "name": "Wikipedia",
        "path": "wikimedia/wikipedia",
        "config": "20231101.en",
        "text_field": "text",
        "weight": 0.20,
    },
    {
    "name": "PG-19",
    "path": "emozilla/pg19",
    "config": None,
    "text_field": "text",
    "weight": 0.10,
},
]

SHUFFLE_BUFFER = 10_000
SEED = 42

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

# ==========================================
# CALCULATE TOKEN TARGETS
# ==========================================

for source in SOURCES:
    source["train_target"] = int(
        TARGET_TRAIN_TOKENS * source["weight"]
    )
    source["val_target"] = int(
        TARGET_VAL_TOKENS * source["weight"]
    )

# Correct any rounding differences.
SOURCES[-1]["train_target"] += (
    TARGET_TRAIN_TOKENS
    - sum(s["train_target"] for s in SOURCES)
)

SOURCES[-1]["val_target"] += (
    TARGET_VAL_TOKENS
    - sum(s["val_target"] for s in SOURCES)
)

# ==========================================
# SAVE METADATA
# ==========================================

metadata = {
    "stage": "mixed_dataset",
    "tokenizer": TOKENIZER_MODEL,
    "vocab_size": VOCAB_SIZE,
    "bos_token_id": BOS_ID,
    "eos_token_id": EOS_ID,
    "pad_token_id": PAD_ID,
    "dtype": "uint16",
    "target_train_tokens": TARGET_TRAIN_TOKENS,
    "target_val_tokens": TARGET_VAL_TOKENS,
    "sources": [
        {
            "name": s["name"],
            "path": s["path"],
            "config": s["config"],
            "weight": s["weight"],
            "train_target": s["train_target"],
            "val_target": s["val_target"],
        }
        for s in SOURCES
    ],
}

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
    source["train_tokens"] = 0
    source["val_tokens"] = 0
    source["train_docs"] = 0
    source["val_docs"] = 0
    source["exhausted"] = False

# ==========================================
# HELPER: CHECK COMPLETION
# ==========================================

def source_finished(source):
    return (
        source["train_tokens"] >= source["train_target"]
        and source["val_tokens"] >= source["val_target"]
    )


def source_score(source):
    train_remaining = max(
        0,
        source["train_target"] - source["train_tokens"]
    )

    val_remaining = max(
        0,
        source["val_target"] - source["val_tokens"]
    )

    train_fraction = (
        train_remaining / source["train_target"]
    )

    val_fraction = (
        val_remaining / source["val_target"]
    )

    return max(train_fraction, val_fraction)


def clip_tokens(ids, remaining):
    if len(ids) <= remaining:
        return ids

    if remaining == 1:
        return [EOS_ID]

    ids = ids[:remaining]
    ids[-1] = EOS_ID

    return ids

# ==========================================
# PROCESS AND INTERLEAVE DOCUMENTS
# ==========================================

print("\nStarting mixed-dataset preprocessing...")

with open("mixed_train.bin", "wb") as train_file, \
     open("mixed_test.bin", "wb") as test_file:

    total_train = 0
    total_val = 0

    progress = tqdm(
        total=TARGET_TRAIN_TOKENS + TARGET_VAL_TOKENS,
        desc="Mixed dataset tokens",
    )

    while (
        total_train < TARGET_TRAIN_TOKENS
        or total_val < TARGET_VAL_TOKENS
    ):

        active = [
            s for s in SOURCES
            if not s["exhausted"]
            and not source_finished(s)
        ]

        if not active:
            break

        # Choose the source furthest behind its target.
        source = max(active, key=source_score)

        try:
            row = next(source["iterator"])

        except StopIteration:
            source["exhausted"] = True
            continue

        text = row.get(source["text_field"], "")

        if not isinstance(text, str) or not text.strip():
            continue

        # Use URL/title when available for deterministic splitting.
        key = (
            row.get("url")
            or row.get("title")
            or text
        )

        digest = hashlib.sha256(
            str(key).encode("utf-8")
        ).digest()

        is_validation = digest[0] < 13

        # Tokenize document.
        ids = sp.encode(text, out_type=int)

        if not ids:
            continue

        ids = [BOS_ID] + ids + [EOS_ID]

        if is_validation:

            remaining = (
                source["val_target"]
                - source["val_tokens"]
            )

            if remaining <= 0:
                continue

            ids = clip_tokens(ids, remaining)

            np.asarray(
                ids,
                dtype=np.uint16
            ).tofile(test_file)

            count = len(ids)

            source["val_tokens"] += count
            source["val_docs"] += 1

            total_val += count

        else:

            remaining = (
                source["train_target"]
                - source["train_tokens"]
            )

            if remaining <= 0:
                continue

            ids = clip_tokens(ids, remaining)

            np.asarray(
                ids,
                dtype=np.uint16
            ).tofile(train_file)

            count = len(ids)

            source["train_tokens"] += count
            source["train_docs"] += 1

            total_train += count

        progress.update(count)

    progress.close()

# ==========================================
# FINAL REPORT
# ==========================================

print("\n========== MIXED DATASET COMPLETE ==========")

print(f"Total training tokens: {total_train:,}")
print(f"Total validation tokens: {total_val:,}")

print("\nDataset breakdown:")

for source in SOURCES:
    print(f"\n{source['name']}")
    print(f"  Training tokens: {source['train_tokens']:,}")
    print(f"  Validation tokens: {source['val_tokens']:,}")
    print(f"  Training documents: {source['train_docs']:,}")
    print(f"  Validation documents: {source['val_docs']:,}")

metadata["actual_train_tokens"] = total_train
metadata["actual_val_tokens"] = total_val

metadata["actual_sources"] = [
    {
        "name": s["name"],
        "train_tokens": s["train_tokens"],
        "val_tokens": s["val_tokens"],
        "train_docs": s["train_docs"],
        "val_docs": s["val_docs"],
    }
    for s in SOURCES
]

with open("mixed_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nGenerated files:")
print("mixed_train.bin")
print("mixed_test.bin")
print("mixed_metadata.json")

if (
    total_train < TARGET_TRAIN_TOKENS
    or total_val < TARGET_VAL_TOKENS
):
    print("\nWARNING: Not all token targets were reached.")
    print("Check dataset availability and the final report.")
else:
    print("\nAll token targets reached successfully!")
