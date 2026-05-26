import os
import sys
import time
import argparse
import functools
import importlib
from pathlib import Path


# ============================================================
# Important debug envs.
# Set before importing vLLM.
# ============================================================

os.environ.setdefault("VLLM_LOGGING_LEVEL", "DEBUG")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# vLLM V1 offline engine may run EngineCore in another process.
# For source-level learning, single-process is easier if supported.
# If this env is not recognized by your vLLM version, it is harmless.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


TRACE_DEPTH = 0
PATCHED = []
MISSING = []


def now_ms():
    return time.time() * 1000.0


def pid_prefix():
    return f"pid={os.getpid()}"


def short_obj(x, max_len=160):
    try:
        s = repr(x)
    except Exception:
        s = f"<unreprable {type(x)}>"
    s = s.replace("\n", " ")
    if len(s) > max_len:
        s = s[:max_len] + "..."
    return s


def summarize_args(args, kwargs):
    parts = []

    # args[0] usually self, skip detailed repr
    if len(args) > 0:
        parts.append(f"self={type(args[0]).__name__}")

    for i, a in enumerate(args[1:4], start=1):
        if isinstance(a, (str, int, float, bool, type(None))):
            parts.append(f"arg{i}={short_obj(a)}")
        elif isinstance(a, (list, tuple)):
            parts.append(f"arg{i}={type(a).__name__}(len={len(a)})")
        elif isinstance(a, dict):
            parts.append(f"arg{i}=dict(len={len(a)})")
        else:
            parts.append(f"arg{i}={type(a).__name__}")

    if len(args) > 4:
        parts.append(f"... args_total={len(args)}")

    for k, v in list(kwargs.items())[:6]:
        if isinstance(v, (str, int, float, bool, type(None))):
            parts.append(f"{k}={short_obj(v)}")
        elif isinstance(v, (list, tuple)):
            parts.append(f"{k}={type(v).__name__}(len={len(v)})")
        elif isinstance(v, dict):
            parts.append(f"{k}=dict(len={len(v)})")
        else:
            parts.append(f"{k}={type(v).__name__}")

    if len(kwargs) > 6:
        parts.append(f"... kwargs_total={len(kwargs)}")

    return ", ".join(parts)


def summarize_ret(ret):
    if ret is None:
        return "None"
    if isinstance(ret, (str, int, float, bool)):
        return short_obj(ret)
    if isinstance(ret, (list, tuple)):
        return f"{type(ret).__name__}(len={len(ret)})"
    if isinstance(ret, dict):
        return f"dict(len={len(ret)})"
    return type(ret).__name__


def patch_method(module_name, class_name, method_name, label=None):
    global PATCHED, MISSING

    label = label or f"{module_name}.{class_name}.{method_name}"

    try:
        mod = importlib.import_module(module_name)
    except Exception as e:
        MISSING.append((label, f"import module failed: {type(e).__name__}: {e}"))
        return False

    try:
        cls = getattr(mod, class_name)
    except Exception as e:
        MISSING.append((label, f"class not found: {type(e).__name__}: {e}"))
        return False

    try:
        orig = getattr(cls, method_name)
    except Exception as e:
        MISSING.append((label, f"method not found: {type(e).__name__}: {e}"))
        return False

    if getattr(orig, "__vllm_trace_patched__", False):
        return True

    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        global TRACE_DEPTH
        indent = "  " * TRACE_DEPTH
        start = now_ms()

        print(
            f"{indent}[TRACE ENTER] {pid_prefix()} {label} "
            f"args: {summarize_args(args, kwargs)}",
            flush=True,
        )

        TRACE_DEPTH += 1
        try:
            ret = orig(*args, **kwargs)
            return ret
        finally:
            TRACE_DEPTH -= 1
            dur = now_ms() - start
            # ret may be unavailable if exception happened; handle safely
            try:
                ret_s = summarize_ret(locals().get("ret", "<exception_or_unset>"))
            except Exception:
                ret_s = "<ret_summary_failed>"

            indent2 = "  " * TRACE_DEPTH
            print(
                f"{indent2}[TRACE EXIT ] {pid_prefix()} {label} "
                f"duration_ms={dur:.3f} ret={ret_s}",
                flush=True,
            )

    wrapper.__vllm_trace_patched__ = True

    try:
        setattr(cls, method_name, wrapper)
        PATCHED.append(label)
        return True
    except Exception as e:
        MISSING.append((label, f"setattr failed: {type(e).__name__}: {e}"))
        return False


def install_traces():
    """
    Try both vLLM V0 and V1 internal paths.
    Missing paths are expected because vLLM changes frequently.
    """

    candidates = [
        # Public offline API
        ("vllm.entrypoints.llm", "LLM", "generate", "LLM.generate"),

        # V0 engine path
        ("vllm.engine.llm_engine", "LLMEngine", "add_request", "V0.LLMEngine.add_request"),
        ("vllm.engine.llm_engine", "LLMEngine", "step", "V0.LLMEngine.step"),
        ("vllm.engine.llm_engine", "LLMEngine", "_run_engine", "V0.LLMEngine._run_engine"),

        # V0 scheduler / block manager
        ("vllm.core.scheduler", "Scheduler", "schedule", "V0.Scheduler.schedule"),
        ("vllm.core.block_manager", "BlockSpaceManager", "can_allocate", "V0.BlockSpaceManager.can_allocate"),
        ("vllm.core.block_manager", "BlockSpaceManager", "allocate", "V0.BlockSpaceManager.allocate"),
        ("vllm.core.block_manager", "BlockSpaceManager", "append_slots", "V0.BlockSpaceManager.append_slots"),
        ("vllm.core.block_manager", "BlockSpaceManager", "free", "V0.BlockSpaceManager.free"),

        # V0 worker/model runner
        ("vllm.worker.worker", "Worker", "init_device", "V0.Worker.init_device"),
        ("vllm.worker.worker", "Worker", "load_model", "V0.Worker.load_model"),
        ("vllm.worker.worker", "Worker", "determine_num_available_blocks", "V0.Worker.determine_num_available_blocks"),
        ("vllm.worker.worker", "Worker", "initialize_cache", "V0.Worker.initialize_cache"),
        ("vllm.worker.worker", "Worker", "execute_model", "V0.Worker.execute_model"),

        ("vllm.worker.model_runner", "ModelRunner", "prepare_model_input", "V0.ModelRunner.prepare_model_input"),
        ("vllm.worker.model_runner", "ModelRunner", "execute_model", "V0.ModelRunner.execute_model"),

        # V1 engine core path
        ("vllm.v1.engine.llm_engine", "LLMEngine", "generate", "V1.LLMEngine.generate"),
        ("vllm.v1.engine.llm_engine", "LLMEngine", "add_request", "V1.LLMEngine.add_request"),
        ("vllm.v1.engine.llm_engine", "LLMEngine", "step", "V1.LLMEngine.step"),

        ("vllm.v1.engine.core", "EngineCore", "add_request", "V1.EngineCore.add_request"),
        ("vllm.v1.engine.core", "EngineCore", "step", "V1.EngineCore.step"),
        ("vllm.v1.engine.core", "EngineCore", "run_busy_loop", "V1.EngineCore.run_busy_loop"),
        ("vllm.v1.engine.core", "EngineCore", "execute_model", "V1.EngineCore.execute_model"),

        # V1 scheduler / kv cache
        ("vllm.v1.core.sched.scheduler", "Scheduler", "schedule", "V1.Scheduler.schedule"),
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager", "allocate_slots", "V1.KVCacheManager.allocate_slots"),
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager", "free", "V1.KVCacheManager.free"),

        # Some vLLM versions use this module path
        ("vllm.v1.core.scheduler", "Scheduler", "schedule", "V1.SchedulerAlt.schedule"),

        # V1 worker / model runner
        ("vllm.v1.worker.gpu_worker", "Worker", "init_device", "V1.GPUWorker.init_device"),
        ("vllm.v1.worker.gpu_worker", "Worker", "load_model", "V1.GPUWorker.load_model"),
        ("vllm.v1.worker.gpu_worker", "Worker", "determine_available_memory", "V1.GPUWorker.determine_available_memory"),
        ("vllm.v1.worker.gpu_worker", "Worker", "initialize_from_config", "V1.GPUWorker.initialize_from_config"),
        ("vllm.v1.worker.gpu_worker", "Worker", "execute_model", "V1.GPUWorker.execute_model"),

        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "load_model", "V1.GPUModelRunner.load_model"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "execute_model", "V1.GPUModelRunner.execute_model"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "prepare_model_input", "V1.GPUModelRunner.prepare_model_input"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "_prepare_inputs", "V1.GPUModelRunner._prepare_inputs"),
    ]

    for module_name, class_name, method_name, label in candidates:
        patch_method(module_name, class_name, method_name, label)

    print("=" * 100)
    print("[Trace] Patched methods:")
    for x in PATCHED:
        print("  [PATCHED]", x)
    print("-" * 100)
    print("[Trace] Missing methods are normal across vLLM versions.")
    print("[Trace] Missing count:", len(MISSING))
    for label, reason in MISSING[:40]:
        print("  [MISSING]", label, "::", reason)
    if len(MISSING) > 40:
        print(f"  ... {len(MISSING) - 40} more missing entries omitted")
    print("=" * 100, flush=True)


def print_env_info():
    print("=" * 100)
    print("[Env] Python:", sys.version.replace("\n", " "))
    print("[Env] CWD:", os.getcwd())
    print("[Env] CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>"))
    print("[Env] VLLM_LOGGING_LEVEL:", os.environ.get("VLLM_LOGGING_LEVEL", "<not set>"))
    print("[Env] VLLM_ENABLE_V1_MULTIPROCESSING:", os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "<not set>"))

    try:
        import torch
        print("[Env] torch:", torch.__version__)
        print("[Env] torch.cuda.is_available:", torch.cuda.is_available())
        print("[Env] torch.version.cuda:", torch.version.cuda)
        if torch.cuda.is_available():
            print("[Env] GPU count:", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"[Env] GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"[Env] GPU {i} memory: {props.total_memory / 1024 ** 3:.3f} GB")
    except Exception as e:
        print("[Env] torch check failed:", repr(e))

    try:
        import vllm
        print("[Env] vllm:", vllm.__version__)
    except Exception as e:
        print("[Env] vllm check failed:", repr(e))

    print("=" * 100, flush=True)


def check_model_dir(model_path):
    p = Path(model_path)
    print("=" * 100)
    print("[Model] path:", model_path)
    print("[Model] exists:", p.exists())
    print("[Model] is_dir:", p.is_dir())

    if not p.exists():
        raise FileNotFoundError(model_path)

    print("[Model] files:")
    for x in sorted(p.iterdir()):
        if x.is_file():
            print(f"  - {x.name:35s} {x.stat().st_size / 1024 / 1024:.3f} MB")
        else:
            print(f"  - {x.name:35s} <DIR>")
    print("=" * 100, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2",
    )
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--num-prompts", type=int, default=4)
    args = parser.parse_args()

    print_env_info()
    check_model_dir(args.model)

    # Install monkey-patch before constructing LLM.
    install_traces()

    from vllm import LLM, SamplingParams

    prompts_all = [
        "Hello, my name is",
        "The capital of France is",
        "Large language models are",
        "KV cache is important because",
    ]
    prompts = prompts_all[: args.num_prompts]

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    print("=" * 100)
    print("[Run] Constructing LLM")
    print("[Run] model:", args.model)
    print("[Run] dtype:", args.dtype)
    print("[Run] max_model_len:", args.max_model_len)
    print("[Run] max_tokens:", args.max_tokens)
    print("[Run] num_prompts:", len(prompts))
    print("=" * 100, flush=True)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype=args.dtype,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        trust_remote_code=False,
    )

    print("=" * 100)
    print("[Run] Calling llm.generate()")
    print("=" * 100, flush=True)

    outputs = llm.generate(prompts, sampling_params)

    print("=" * 100)
    print("[Result] Generation finished")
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
    print("[Done]", flush=True)


if __name__ == "__main__":
    main()
