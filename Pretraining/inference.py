from hybridbrain import HybridBrainForCausalLM, HybridBrainTokenizer

BASE_MODEL_ID = "MrNaveen/hybridbrain-70M"  # Or "MrNaveen/hybridbrain" with weights_filename="latest_v2_stage2.pt"

tokenizer = HybridBrainTokenizer.from_pretrained(BASE_MODEL_ID)
model = HybridBrainForCausalLM.from_pretrained(BASE_MODEL_ID)

prompts = [
    "Once upon a time, in a quiet village near the river,",
    "The solar system consists of eight planets that orbit around",
    "Machine learning is a powerful technology that helps computers",
    '"Where are you going so early?" asked Maya. Rohan smiled and replied, "',
]

for idx, prompt in enumerate(prompts, start=1):
    completion = model.generate_text(
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        penalty_window=256,
    )
    print(f"\n=== Completion {idx} ===")
    print(completion)
