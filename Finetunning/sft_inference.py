from hybridbrain import HybridBrainForCausalLM, HybridBrainTokenizer

tokenizer = HybridBrainTokenizer.from_pretrained("MrNaveen/hybridbrain-Instruct-70M")
model = HybridBrainForCausalLM.from_pretrained("MrNaveen/hybridbrain-Instruct-70M")

print(model.generate_reply(tokenizer, "What is Photosynthesis?",system_message="You are a helpful, concise assistant.",
        max_new_tokens=160,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        penalty_window=256,))
