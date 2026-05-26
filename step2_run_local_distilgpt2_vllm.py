import os
import sys
import argparse
from pathlib import Path

# 尽量在 import vllm 前设置日志级别
os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def check_model_dir(model_path: str):
    p = Path(model_path)
    print("=" * 100)
    print("[Check] Model path:", model_path)
    print("[Check] Exists:", p.exists())
    print("[Check] Is dir:", p.is_dir())

    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    if not p.is_dir():
        raise NotADirectoryError(f"Model path is not a directory: {model_path}")

    print("[Check] Files:")
    for x in sorted(p.iterdir()):
        if x.is_file():
            print(f"  - {x.name:35s} {x.stat().st_size / 1024 / 1024:.3f} MB")
        else:
            print(f"  - {x.name:35s} <DIR>")

    required_any_weight = [
        "pytorch_model.bin",
        "model.safetensors",
    ]
    has_weight = any((p / name).exists() for name in required_any_weight)

    if not has_weight:
        print("[Warn] No pytorch_model.bin or model.safetensors found.")
        print("[Warn] vLLM may fail if weights are missing.")

    if not (p / "config.json").exists():
        print("[Warn] config.json not found.")

    if not ((p / "tokenizer.json").exists() or (p / "tokenizer_config.json").exists()):
        print("[Warn] tokenizer.json/tokenizer_config.json not found.")

    print("=" * 100)


def print_env_info():
    print("=" * 100)
    print("[Env] Python:", sys.version.replace("\n", " "))
    print("[Env] CWD:", os.getcwd())
    print("[Env] CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>"))
    print("[Env] VLLM_LOGGING_LEVEL:", os.environ.get("VLLM_LOGGING_LEVEL", "<not set>"))

    try:
        import torch
        print("[Env] torch:", torch.__version__)
        print("[Env] torch.cuda.is_available:", torch.cuda.is_available())
        print("[Env] torch.version.cuda:", torch.version.cuda)
        if torch.cuda.is_available():
            print("[Env] GPU count:", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                print(f"[Env] GPU {i}:", torch.cuda.get_device_name(i))
                props = torch.cuda.get_device_properties(i)
                print(f"[Env] GPU {i} total memory: {props.total_memory / 1024 ** 3:.3f} GB")
    except Exception as e:
        print("[Env] Failed to import/check torch:", repr(e))

    try:
        import vllm
        print("[Env] vllm:", vllm.__version__)
    except Exception as e:
        print("[Env] Failed to import/check vllm:", repr(e))

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2",
        help="Local HF model directory.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=256,
        help="Limit max context length to reduce memory usage.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Number of generated tokens.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.40,
        help="Fraction of GPU memory used by vLLM.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["auto", "float16", "bfloat16", "float32"],
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Usually not needed for distilgpt2.",
    )
    args = parser.parse_args()

    print_env_info()
    check_model_dir(args.model)

    # import 放这里，确保前面的环境变量先生效
    from vllm import LLM, SamplingParams

    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "Large language models are",
        "KV cache is important because",
    ]

    print("=" * 100)
    print("[Run] Creating SamplingParams")
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )
    print("[Run] SamplingParams:", sampling_params)
    print("=" * 100)

    print("[Run] Creating vLLM LLM engine")
    print("[Run] model:", args.model)
    print("[Run] dtype:", args.dtype)
    print("[Run] max_model_len:", args.max_model_len)
    print("[Run] gpu_memory_utilization:", args.gpu_memory_utilization)
    print("=" * 100)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype=args.dtype,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=True,
    )

    print("=" * 100)
    print("[Run] LLM engine created.")
    print("[Run] Start generate.")
    print("=" * 100)

    outputs = llm.generate(prompts, sampling_params)

    print("=" * 100)
    print("[Result] Generation finished.")
    print("=" * 100)

    for i, output in enumerate(outputs):
        print("=" * 100)
        print(f"[Request {i}]")
        print("[Prompt]")
        print(output.prompt)
        print("[Generated]")
        print(output.outputs[0].text)
        print("[Token IDs]")
        print(output.outputs[0].token_ids)
        print("[Finish reason]")
        print(output.outputs[0].finish_reason)

    print("=" * 100)
    print("[Done]")


if __name__ == "__main__":
    main()
