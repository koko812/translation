import argparse
import json
import uuid
import datetime
import os
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B-Instruct",
                        help="HuggingFace model name")
    parser.add_argument("--input", type=str, default="wmt23/en-ja.jsonl",
                        help="Input JSONL path (source/target)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSONL path (if None, auto-generate)")
    parser.add_argument("--max_len", type=int, default=8192,
                        help="Max model length")
    parser.add_argument("--batch", type=int, default=128,
                        help="Batch size")
    parser.add_argument("--max_tokens", type=int, default=256,
                        help="Max tokens to generate")
    args = parser.parse_args()

    # 出力パスを自動決定
    if args.output is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        run_id = str(uuid.uuid4())[:8]
        model_short = args.model.split("/")[-1]
        out_dir = os.path.join("results", model_short)
        os.makedirs(out_dir, exist_ok=True)
        args.output = os.path.join(out_dir, f"{timestamp}_{run_id}_pred.jsonl")

    print(f"[INFO] model={args.model}")
    print(f"[INFO] input={args.input}")
    print(f"[INFO] output={args.output}")

    # モデルとトークナイザ準備
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, max_model_len=args.max_len, gpu_memory_utilization=0.6)

    sys_prompt = "Translate English into natural Japanese. Output only the translation."
    def to_prompt(src: str) -> str:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": src},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # 入力読み込み
    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    # バッチ処理
    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i+n]

    done = 0
    with open(args.output, "w", encoding="utf-8") as w:
        for batch in chunks(rows, args.batch):
            prompts = [to_prompt(r["source"]) for r in batch]
            outs = llm.generate(prompts, sp)
            for r, o in zip(batch, outs):
                pred = o.outputs[0].text.strip().replace("\n", " ")
                obj = {"source": r["source"], "target": r.get("target", ""), "pred": pred}
                w.write(json.dumps(obj, ensure_ascii=False) + "\n")
            done += len(batch)
            print(f"[progress] {done}/{len(rows)}")

if __name__ == "__main__":
    main()

