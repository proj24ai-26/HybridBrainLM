from array import array
import hashlib
import os
from datasets import load_dataset
import sentencepiece as spm
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

TOKENIZER_MODEL = "/kaggle/input/datasets/newpy96/checkpoints-hybrid-brain-scratch/Tokenizer_model_16k.model"

TARGET_TRAIN_TOKENS = 1_000_000_000
TARGET_VAL_TOKENS = 10_000_000

# Validation is ~5.08% of documents (digest[0] < 13 out of 256).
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
BATCH_SIZE = 256
FLUSH_TOKENS = 262_144  # 512 KB per flush for uint16
NUM_THREADS = min(8, os.cpu_count() or 4)

# ==========================================
# LOAD TOKENIZER
# ==========================================

sp = spm.SentencePieceProcessor(model_file=TOKENIZER_MODEL)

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
# CALCULATE TOKEN TARGETS
# ==========================================

for source in SOURCES:
    source["train_target"] = int(TARGET_TRAIN_TOKENS * source["weight"])
    source["val_target"] = int(TARGET_VAL_TOKENS * source["weight"])

SOURCES[-1]["train_target"] += TARGET_TRAIN_TOKENS - sum(
    s["train_target"] for s in SOURCES
)
SOURCES[-1]["val_target"] += TARGET_VAL_TOKENS - sum(
    s["val_target"] for s in SOURCES
)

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

    dataset = load_dataset(**kwargs).shuffle(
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
# HELPERS
# ==========================================


def source_finished(source):
    return (
        source["train_tokens"] >= source["train_target"]
        and source["val_tokens"] >= source["val_target"]
    )


def source_score(source):
    train_remaining = max(0, source["train_target"] - source["train_tokens"])
    val_remaining = max(0, source["val_target"] - source["val_tokens"])
    return max(
        train_remaining / source["train_target"],
        val_remaining / source["val_target"],
    )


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
# PROCESS AND INTERLEAVE DOCUMENTS
# ==========================================

print("\nStarting fast mixed-dataset preprocessing...")

train_buf = array("H")
val_buf = array("H")

with (
    open("mixed_train.bin", "wb") as train_file,
    open("mixed_test.bin", "wb") as test_file,
):
    total_train = 0
    total_val = 0

    progress = tqdm(
        total=TARGET_TRAIN_TOKENS + TARGET_VAL_TOKENS,
        desc="Mixed dataset tokens",
    )

    while total_train < TARGET_TRAIN_TOKENS or total_val < TARGET_VAL_TOKENS:
        active = [
            s for s in SOURCES if not s["exhausted"] and not source_finished(s)
        ]
        if not active:
            break

        source = max(active, key=source_score)

        # Pull a batch of valid rows from the selected source
        batch_texts = []
        batch_is_val = []

        while len(batch_texts) < BATCH_SIZE:
            try:
                row = next(source["iterator"])
            except StopIteration:
                source["exhausted"] = True
                break

            text = row.get(source["text_field"], "")
            if not isinstance(text, str) or not text.strip():
                continue

            key = row.get("url") or row.get("title") or text
            digest = hashlib.sha256(str(key).encode("utf-8")).digest()
            is_val = digest[0] < 13

            # Skip rows early if their split target is already full
            if is_val and source["val_tokens"] >= source["val_target"]:
                continue
            if not is_val and source["train_tokens"] >= source["train_target"]:
                continue

            batch_texts.append(text)
            batch_is_val.append(is_val)

        if not batch_texts:
            continue

        # Batch encode all texts at once
        encoded_batch = sp.encode(
            batch_texts, out_type=int, num_threads=NUM_THREADS
        )

        step_tokens = 0

        for ids, is_validation in zip(encoded_batch, batch_is_val):
            if not ids:
                continue

            ids = [BOS_ID] + ids + [EOS_ID]

            if is_validation:
                remaining = source["val_target"] - source["val_tokens"]
                if remaining <= 0:
                    continue

                ids = clip_tokens(ids, remaining)
                val_buf.extend(ids)
                if len(val_buf) >= FLUSH_TOKENS:
                    flush_buffer(val_buf, test_file)

                count = len(ids)
                source["val_tokens"] += count
                source["val_docs"] += 1
                total_val += count
            else:
                remaining = source["train_target"] - source["train_tokens"]
                if remaining <= 0:
                    continue

                ids = clip_tokens(ids, remaining)
                train_buf.extend(ids)
                if len(train_buf) >= FLUSH_TOKENS:
                    flush_buffer(train_buf, train_file)

                count = len(ids)
                source["train_tokens"] += count
                source["train_docs"] += 1
                total_train += count

            step_tokens += count

        if step_tokens:
            progress.update(step_tokens)

    flush_buffer(train_buf, train_file)
    flush_buffer(val_buf, test_file)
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

print("\nGenerated files:")
print("mixed_train.bin")
print("mixed_test.bin")

if total_train < TARGET_TRAIN_TOKENS or total_val < TARGET_VAL_TOKENS:
    print("\nWARNING: Not all token targets were reached.")
    print("Check dataset availability and the final report.")
else:
    print("\nAll token targets reached successfully!")