
from pathlib import Path
import sentencepiece as spm
import os
import time

files = [
    "/kaggle/working/combined_training_data.txt",
]

files = [str(Path(f)) for f in files if Path(f).is_file()]
if not files:
    raise FileNotFoundError("No input text files found")

output_dir = Path(
    "/content/drive/MyDrive/Pretraining_Dataset/sentencepiece_model_50k"
)
output_dir.mkdir(parents=True, exist_ok=True)

model_prefix = str("Tokenizer_model_16k")

start = time.time()

spm.SentencePieceTrainer.train(
    input=",".join(files),
    model_prefix=model_prefix,
    model_type="bpe",
    vocab_size=16384,
    character_coverage=0.9995,

    input_sentence_size=2_000_000,
    shuffle_input_sentence=True,
    num_threads=max(1, os.cpu_count() or 2),
    seed_sentencepiece_size=1_000_000,

    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    pad_piece="[PAD]",
    unk_piece="[UNK]",
    bos_piece="[BOS]",
    eos_piece="[EOS]",
    user_defined_symbols=["<|endoftext|>"],

    hard_vocab_limit=False,
    train_extremely_large_corpus=True,
)

print(f"\nTraining time: {time.time() - start:.2f} seconds")
print("Model:", model_prefix + ".model")
print("Vocabulary:", model_prefix + ".vocab")
