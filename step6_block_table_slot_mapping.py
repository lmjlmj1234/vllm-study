import os
import sys
import time
import argparse
import functools
import importlib
import inspect
from pathlib import Path


os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


STEP_ID = 0


def safe_repr(x, max_len=220):
    try:
        s = repr(x)
    except Exception:
        s = f"<unreprable {type(x).__name__}>"
    s = s.replace("\n", " ")
    if len(s) > max_len:
        s = s[:max_len] + "..."
    return s


def get_attr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def is_simple(x):
    return isinstance(x, (str, int, float, bool, type(None)))


def tensor_summary(x, max_values=24):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            s = f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}"
            if x.numel() <= max_values:
                try:
                    s += f", values={x.detach().cpu().tolist()}"
                except Exception:
                    pass
            else:
                try:
                    flat = x.detach().flatten()[:max_values].cpu().tolist()
                    s += f", head={flat}"
                except Exception:
                    pass
            s += ")"
            return s
    except Exception:
        pass

    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            s = f"ndarray(shape={x.shape}, dtype={x.dtype}"
            if x.size <= max_values:
                s += f", values={x.tolist()}"
            else:
                s += f", head={x.reshape(-1)[:max_values].tolist()}"
            s += ")"
            return s
    except Exception:
        pass

    return None


def brief(x):
    ts = tensor_summary(x)
    if ts is not None:
        return ts

    if x is None:
        return "None"
    if is_simple(x):
        return safe_repr(x)
    if isinstance(x, (list, tuple)):
        return f"{type(x).__name__}(len={len(x)}, head={[brief(i) for i in list(x)[:4]]})"
    if isinstance(x, dict):
        return f"dict(len={len(x)}, keys={list(x.keys())[:12]})"
    return f"{type(x).__module__}.{type(x).__name__}"


def dump_named_attrs(obj, title, names):
    print(f"[DUMP_NAMED] {title}: type={type(obj).__module__}.{type(obj).__name__}")
    for name in names:
        v = get_attr(obj, name, None)
        if v is not None:
            print(f"[DUMP_NAMED]   {name}: {brief(v)}")


def dump_public_attrs(obj, title, max_attrs=120):
    print(f"[DUMP_PUBLIC] {title}: type={type(obj).__module__}.{type(obj).__name__}")

    try:
        names = [n for n in dir(obj) if not n.startswith("__")]
    except Exception as e:
        print(f"[DUMP_PUBLIC]   dir failed: {type(e).__name__}: {e}")
        return

    count = 0
    for name in names:
        if count >= max_attrs:
            print(f"[DUMP_PUBLIC]   ... truncated after {max_attrs}")
            break

        try:
            v = getattr(obj, name)
        except Exception:
            continue

        if callable(v):
            continue

        ts = tensor_summary(v)
        if ts is not None:
            print(f"[DUMP_PUBLIC]   {name}: {ts}")
            count += 1
            continue

        if is_simple(v):
            print(f"[DUMP_PUBLIC]   {name}: {safe_repr(v)}")
        elif isinstance(v, (list, tuple)):
            print(f"[DUMP_PUBLIC]   {name}: {brief(v)}")
        elif isinstance(v, dict):
            print(f"[DUMP_PUBLIC]   {name}: dict(len={len(v)}, keys={list(v.keys())[:12]})")
            for k, item in list(v.items())[:6]:
                print(f"[DUMP_PUBLIC]      {safe_repr(k)} -> {brief(item)}")
        else:
            print(f"[DUMP_PUBLIC]   {name}: {brief(v)}")

        count += 1


def recursively_find_interesting(obj, title, depth=0, max_depth=2, visited=None):
    if visited is None:
        visited = set()

    if obj is None:
        return

    oid = id(obj)
    if oid in visited:
        return
    visited.add(oid)

    indent = "  " * depth
    print(f"{indent}[RECURSE] {title}: {brief(obj)}")

    interesting_names = [
        "input_ids",
        "positions",
        "position_ids",
        "slot_mapping",
        "slot_mappings",
        "block_table",
        "block_tables",
        "seq_lens",
        "query_lens",
        "context_lens",
        "max_seq_len",
        "max_query_len",
        "attn_metadata",
        "attention_metadata",
        "attn_mask",
        "metadata",
        "num_prefill_tokens",
        "num_decode_tokens",
        "num_tokens",
        "num_reqs",
        "request_ids",
        "req_ids",
    ]

    for name in interesting_names:
        v = get_attr(obj, name, None)
        if v is not None:
            print(f"{indent}[INTERESTING] {title}.{name}: {brief(v)}")
            ts = tensor_summary(v)
            if ts is None and not is_simple(v) and depth < max_depth:
                recursively_find_interesting(v, f"{title}.{name}", depth + 1, max_depth, visited)

    if depth >= max_depth:
        return

    # Explore public non-callable object attributes lightly.
    try:
        names = [n for n in dir(obj) if not n.startswith("_")]
    except Exception:
        return

    for name in names[:80]:
        try:
            v = getattr(obj, name)
        except Exception:
            continue
        if callable(v):
            continue
        if is_simple(v):
            continue
        if isinstance(v, (str, bytes)):
            continue

        # Avoid huge containers except tensors/arrays.
        if isinstance(v, (list, tuple, dict)):
            continue

        if tensor_summary(v) is not None:
            print(f"{indent}[TENSOR_FOUND] {title}.{name}: {brief(v)}")
        elif any(key in name.lower() for key in [
            "input", "position", "slot", "block", "attn", "attention",
            "metadata", "seq", "query", "token", "req"
        ]):
            recursively_find_interesting(v, f"{title}.{name}", depth + 1, max_depth, visited)


def patch_method(module_name, class_name, method_name, factory, label):
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        orig = getattr(cls, method_name)
    except Exception as e:
        print(f"[PATCH MISSING] {label}: {type(e).__name__}: {e}")
        return False

    if getattr(orig, "__slot_mapping_patched__", False):
        print(f"[PATCH SKIP] {label}")
        return True

    wrapper = factory(orig, label)
    wrapper.__slot_mapping_patched__ = True
    setattr(cls, method_name, wrapper)
    print(f"[PATCH OK] {label}")
    return True


def scheduler_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        global STEP_ID
        STEP_ID += 1
        sid = STEP_ID

        print("\n" + "#" * 100)
        print(f"[SCHED_ENTER] step={sid} {label}")
        print("#" * 100)

        out = orig(self, *args, **kwargs)

        print(f"[SCHED_EXIT] step={sid} ret={brief(out)}")

        for name in [
            "scheduled_new_reqs",
            "scheduled_running_reqs",
            "num_scheduled_tokens",
            "total_num_scheduled_tokens",
            "scheduled_req_ids",
            "finished_req_ids",
        ]:
            v = get_attr(out, name, None)
            if v is not None:
                print(f"[SCHED_OUT] {name}: {brief(v)}")
                if isinstance(v, dict):
                    for k, item in list(v.items())[:12]:
                        print(f"[SCHED_OUT]   {safe_repr(k)} -> {brief(item)}")
                elif isinstance(v, (list, tuple)):
                    for i, item in enumerate(v[:12]):
                        print(f"[SCHED_OUT]   [{i}] {brief(item)}")

        print("#" * 100 + "\n")
        return out

    return wrapper


def kv_allocate_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, request, num_new_tokens, *args, **kwargs):
        print("-" * 100)
        print(f"[KV_ALLOC] step={STEP_ID} {label} num_new_tokens={num_new_tokens}")

        rid = get_attr(request, "request_id", None)
        nct = get_attr(request, "num_computed_tokens", None)
        nt = get_attr(request, "num_tokens", None)
        ptok = get_attr(request, "prompt_token_ids", None)

        print(f"[KV_ALLOC] request_id={rid} num_computed_tokens={nct} num_tokens={nt}")
        if ptok is not None:
            print(f"[KV_ALLOC] prompt_token_ids_len={len(ptok)} head={list(ptok)[:20]}")

        ret = orig(self, request, num_new_tokens, *args, **kwargs)

        print(f"[KV_ALLOC] return={brief(ret)}")
        dump_public_attrs(ret, "KVCacheBlocks return", max_attrs=80)

        # Try manager state.
        block_pool = get_attr(self, "block_pool", None)
        if block_pool is not None:
            m = get_attr(block_pool, "get_num_free_blocks", None)
            if callable(m):
                try:
                    print(f"[KV_ALLOC] block_pool.get_num_free_blocks()={m()}")
                except Exception as e:
                    print(f"[KV_ALLOC] get_num_free_blocks failed: {e}")

        print("-" * 100)
        return ret

    return wrapper


def prepare_inputs_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, scheduler_output, *args, **kwargs):
        print("\n" + "=" * 100)
        print(f"[PREPARE_ENTER] step={STEP_ID} {label}")
        print("=" * 100)

        print("[PREPARE] scheduler_output:")
        dump_public_attrs(scheduler_output, "SchedulerOutput", max_attrs=120)

        ret = orig(self, scheduler_output, *args, **kwargs)

        print(f"[PREPARE_EXIT] step={STEP_ID} ret={brief(ret)}")

        if isinstance(ret, tuple):
            for i, item in enumerate(ret):
                print("\n" + "*" * 80)
                print(f"[PREPARE_RET] tuple[{i}] = {brief(item)}")
                print("*" * 80)

                dump_named_attrs(
                    item,
                    f"prepare_ret[{i}] named attrs",
                    [
                        "input_ids",
                        "positions",
                        "position_ids",
                        "slot_mapping",
                        "slot_mappings",
                        "block_table",
                        "block_tables",
                        "attn_metadata",
                        "attention_metadata",
                        "seq_lens",
                        "query_lens",
                        "context_lens",
                        "num_prefill_tokens",
                        "num_decode_tokens",
                        "num_tokens",
                        "num_reqs",
                        "request_ids",
                        "req_ids",
                    ],
                )

                dump_public_attrs(item, f"prepare_ret[{i}] public attrs", max_attrs=120)
                recursively_find_interesting(item, f"prepare_ret[{i}]", max_depth=2)

        else:
            dump_public_attrs(ret, "prepare return public attrs", max_attrs=120)
            recursively_find_interesting(ret, "prepare_ret", max_depth=2)

        print("=" * 100 + "\n")
        return ret

    return wrapper


def execute_model_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, scheduler_output, *args, **kwargs):
        print("\n" + "=" * 100)
        print(f"[MODEL_EXEC_ENTER] step={STEP_ID} {label}")
        print("=" * 100)

        ret = orig(self, scheduler_output, *args, **kwargs)

        print(f"[MODEL_EXEC_EXIT] step={STEP_ID} ret={brief(ret)}")
        print("=" * 100 + "\n")
        return ret

    return wrapper


def install_patches():
    print("=" * 100)
    print("[Install patches]")

    patch_method(
        "vllm.v1.core.sched.scheduler",
        "Scheduler",
        "schedule",
        scheduler_wrapper,
        "V1.Scheduler.schedule",
    )
    patch_method(
        "vllm.v1.core.sched.scheduler",
        "AsyncScheduler",
        "schedule",
        scheduler_wrapper,
        "V1.AsyncScheduler.schedule",
    )
    patch_method(
        "vllm.v1.core.kv_cache_manager",
        "KVCacheManager",
        "allocate_slots",
        kv_allocate_wrapper,
        "V1.KVCacheManager.allocate_slots",
    )
    patch_method(
        "vllm.v1.worker.gpu_model_runner",
        "GPUModelRunner",
        "_prepare_inputs",
        prepare_inputs_wrapper,
        "V1.GPUModelRunner._prepare_inputs",
    )
    patch_method(
        "vllm.v1.worker.gpu_model_runner",
        "GPUModelRunner",
        "execute_model",
        execute_model_wrapper,
        "V1.GPUModelRunner.execute_model",
    )

    print("=" * 100)


def print_source_locations():
    print("=" * 100)
    print("[Source locations]")
    targets = [
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager"),
        ("vllm.v1.core.block_pool", "BlockPool"),
        ("vllm.v1.core.kv_cache_utils", "KVCacheBlock"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
        ("vllm.v1.core.sched.scheduler", "Scheduler"),
        ("vllm.v1.core.sched.scheduler", "AsyncScheduler"),
    ]
    for module_name, class_name in targets:
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, class_name)
            print(f"[SRC] {module_name}.{class_name}: {inspect.getsourcefile(cls)}")
        except Exception as e:
            print(f"[SRC] {module_name}.{class_name}: missing: {type(e).__name__}: {e}")
    print("=" * 100)


def print_env_info():
    print("=" * 100)
    print("[Env] Python:", sys.version.replace("\n", " "))
    print("[Env] CWD:", os.getcwd())
    print("[Env] CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>"))

    try:
        import torch
        print("[Env] torch:", torch.__version__)
        print("[Env] cuda available:", torch.cuda.is_available())
        print("[Env] torch cuda:", torch.version.cuda)
        if torch.cuda.is_available():
            print("[Env] GPU:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("[Env] torch failed:", repr(e))

    try:
        import vllm
        print("[Env] vllm:", vllm.__version__)
        print("[Env] vllm file:", vllm.__file__)
    except Exception as e:
        print("[Env] vllm failed:", repr(e))

    print("=" * 100)


def check_model_dir(model):
    p = Path(model)
    print("=" * 100)
    print("[Model] path:", model)
    print("[Model] exists:", p.exists())
    print("[Model] is_dir:", p.is_dir())
    if not p.exists():
        raise FileNotFoundError(model)
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2",
    )
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=2)
    parser.add_argument("--num-prompts", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--dtype", type=str, default="float16")
    args = parser.parse_args()

    print_env_info()
    check_model_dir(args.model)
    install_patches()
    print_source_locations()

    from vllm import LLM, SamplingParams

    prompts_all = [
        "Hello, my name is",
        "The capital of France is",
        "Large language models are",
        "KV cache is important because",
    ]
    prompts = prompts_all[:args.num_prompts]

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    print("=" * 100)
    print("[Run] Constructing LLM")
    print("[Run] prompts:", prompts)
    print("[Run] max_tokens:", args.max_tokens)
    print("=" * 100)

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
    print("=" * 100)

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
    print("[Done]")


if __name__ == "__main__":
    main()
