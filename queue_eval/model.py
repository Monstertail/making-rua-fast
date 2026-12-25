"""Single-flight, stateless semantic router. Run inside the separate MLX environment."""

import json
import sys
import time
from pathlib import Path

REV = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"
NAME = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
MODEL_PATH = Path(__file__).resolve().parents[1] / ".cache" / NAME


def messages(want, a, b):
    def question(x, y, z):
        return {
            "role": "user",
            "content": f"Which bin contains {z} items?\nA: {x}\nB: {y}\nGive only A or B.",
        }

    req = []
    for x, y, z in [
        ("green", "yellow", "green"),
        ("orange", "violet", "violet"),
        ("red", "blue", "blue"),
        ("red", "blue", "red"),
    ]:
        req.extend((question(x, y, z), {"role": "assistant", "content": "A" if x == z else "B"}))
    return req + [question(a, b, want)]


def main():
    from huggingface_hub import snapshot_download
    from mlx_lm import generate, load

    if not (MODEL_PATH / "model.safetensors").exists():
        snapshot_download(
            NAME, revision=REV, local_dir=MODEL_PATH, allow_patterns=["*.safetensors", "*.json", "*.txt"]
        )
    model, tok = load(str(MODEL_PATH))
    for line in sys.stdin:
        start = time.monotonic()
        prompt = tok.apply_chat_template(
            messages(*json.loads(line)), add_generation_prompt=True, tokenize=False
        )
        out = generate(model, tok, prompt=prompt, max_tokens=1)
        print(json.dumps({"raw": out, "compute": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    main()
