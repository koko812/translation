from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct")

messages = [
    {"role": "system", "content": "Translate English into natural Japanese."},
    {"role": "user", "content": "The weather is nice today."}
]

# Hugging Face の関数で chat template を適用
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

sp = SamplingParams(temperature=0.0, max_tokens=256)
out = llm.generate([prompt], sp)
print(out[0].outputs[0].text)

