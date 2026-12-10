"""Compare CPU FP32 and dynamic INT8 inference on the same local Qwen checkpoint."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .config import DEFAULT_MODELS
from .models import LocalModel


def storage_bytes(state):
    storages = {}

    def collect(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    collect(state)
    return sum(storages.values())


@torch.inference_mode()
def benchmark(model, inputs, tokens, repeats, pad):
    def generate(count):
        return model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            do_sample=False, temperature=None, top_k=None, top_p=None,
            min_new_tokens=count, max_new_tokens=count, pad_token_id=pad,
        )

    generate(4)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        output = generate(tokens)
        times.append(perf_counter() - start)
        assert output.shape[-1] - inputs.shape[-1] == tokens
    return {
        "state_tensor_mib": storage_bytes(model.state_dict()) / 2**20,
        "median_seconds": median(times),
        "tokens_per_second": tokens / median(times),
        "seconds_each": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tokens, args.threads, args.repeats) < 1:
        parser.error("tokens, threads and repeats must be positive")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    torch.set_num_threads(args.threads)
    source = DEFAULT_MODELS["llm"]
    model = LocalModel("llm", source, "cpu", offline=True)
    question = "請用繁體中文說明為什麼回答法規問題時需要附上來源。"
    ids, _ = model.prompt_ids(question, "zh")
    inputs = torch.tensor([ids])
    pad = model.tokenizer.pad_token_id or model.tokenizer.eos_token_id
    fp32 = benchmark(model.network, inputs, args.tokens, args.repeats, pad)
    quantized = torch.ao.quantization.quantize_dynamic(
        model.network, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
    )
    int8 = benchmark(quantized, inputs, args.tokens, args.repeats, pad)
    report = {
        "model": source, "revision": model.identity, "torch": str(torch.__version__),
        "cpu": platform.processor(), "threads": args.threads,
        "quantized_engine": torch.backends.quantized.engine, "prompt": question,
        "prompt_tokens": len(ids), "new_tokens": args.tokens, "repeats": args.repeats,
        "fp32": fp32, "dynamic_int8_linear": int8,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
