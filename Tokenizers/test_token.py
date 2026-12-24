import numpy as np
import sentencepiece as spm

BIN_PATH = "cosmopedia_tokens.bin"
TOKENIZER_PATH = "Tokenizer_model_50k.model"

sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)

tokens = np.memmap(BIN_PATH, dtype=np.uint16, mode="r")

print("Tokenizer vocabulary:", sp.vocab_size())
print("Tokenizer EOS ID:", sp.eos_id())
print("Tokenizer BOS ID:", sp.bos_id())

# Extract and decode first 5 EOS-separated documents
start = 0
shown = 0

for i, token in enumerate(tokens):
    if int(token) == sp.eos_id():
        segment = tokens[start:i].tolist()

        if segment:
            print(f"\n{'=' * 60}")
            print("DOCUMENT", shown + 1)
            print("Token count:", len(segment))
            print(sp.decode(segment[:500]))

            shown += 1

        start = i + 1

        if shown >= 5:
            break