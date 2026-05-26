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


GLOBAL_STEP = 0
GLOBAL_ALLOC = 0
GLOBAL_FREE = 0


def now_ms():
    return time.time() * 1000.0


def safe_repr(x, max_len=240):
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


def brief(obj):
    if obj is None:
        return "None"
    if is_simple(obj):
        return safe_repr(obj)
    if isinstance(obj, (list, tuple)):
        return f"{type(obj).__name__}(len={len(obj)}, head={list(obj)[:8]})"
    if isinstance(obj, dict):
        return f"dict(len={len(obj)}, keys={list(obj.keys())[:8]})"

    fields = []
    for name in [
        "request_id",
        "req_id",
        "id",
        "status",
        "num_computed_tokens",
        "num_tokens",
        "num_prompt_tokens",
        "num_output_tokens",
    ]:
        v = get_attr(obj, name, None)
        if v is not None and is_simple(v):
            fields.append(f"{name}={v}")

    if fields:
        return f"{type(obj).__name__}({', '.join(fields)})"

    return f"{type(obj).__module__}.{type(obj).__name__}"


def dump_obj_attrs(obj, title, max_attrs=120):
    print(f"[DUMP] {title}: type={type(obj).__module__}.{type(obj).__name__}")

    try:
        names = [n for n in dir(obj) if not n.startswith("__")]
    except Exception as e:
        print(f"[DUMP]   dir failed: {e}")
        return

    count = 0
    for name in names:
        if count >= max_attrs:
            print(f"[DUMP]   ... truncated after {max_attrs}")
            break

        try:
            v = getattr(obj, name)
        except Exception as e:
            print(f"[DUMP]   {name}: <getattr failed {type(e).__name__}: {e}>")
            count += 1
            continue

        if callable(v):
            continue

        if is_simple(v):
            print(f"[DUMP]   {name}: {safe_repr(v)}")
        elif isinstance(v, (list, tuple)):
            head = []
            try:
                head = list(v)[:8]
            except Exception:
                pass
            print(f"[DUMP]   {name}: {type(v).__name__}(len={len(v)}, head={safe_repr(head)})")
        elif isinstance(v, dict):
            print(f"[DUMP]   {name}: dict(len={len(v)}, keys={list(v.keys())[:12]})")
        else:
            print(f"[DUMP]   {name}: {brief(v)}")

        count += 1


def summarize_request(req, prefix="[REQ]"):
    print(f"{prefix} type={type(req).__module__}.{type(req).__name__}")

    for name in [
        "request_id",
        "req_id",
        "id",
        "status",
        "num_computed_tokens",
        "num_tokens",
        "num_prompt_tokens",
        "num_output_tokens",
        "num_cached_tokens",
        "prompt_token_ids",
        "all_token_ids",
        "output_token_ids",
    ]:
        v = get_attr(req, name, None)
        if v is None:
            continue

        if isinstance(v, (list, tuple)):
            print(f"{prefix}   {name}: {type(v).__name__}(len={len(v)}, head={list(v)[:16]})")
        elif isinstance(v, dict):
            print(f"{prefix}   {name}: dict(len={len(v)}, keys={list(v.keys())[:8]})")
        else:
            print(f"{prefix}   {name}: {safe_repr(v)}")


def dump_kv_manager_state(kv_mgr, title):
    print("\n" + "~" * 110)
    print(f"[KV_MGR_STATE] {title}")
    print(f"[KV_MGR_STATE] type={type(kv_mgr).__module__}.{type(kv_mgr).__name__}")

    interesting_attrs = [
        "block_size",
        "num_gpu_blocks",
        "num_cpu_blocks",
        "num_total_gpu_blocks",
        "kv_cache_config",
        "cache_config",
        "block_pool",
        "req_to_blocks",
        "req_to_block_hashes",
        "cached_block_hash_to_block",
        "coordinator",
        "single_type_managers",
    ]

    for name in interesting_attrs:
        v = get_attr(kv_mgr, name, None)
        if v is None:
            continue

        if is_simple(v):
            print(f"[KV_MGR_STATE] {name}: {safe_repr(v)}")
        elif isinstance(v, (list, tuple)):
            print(f"[KV_MGR_STATE] {name}: {type(v).__name__}(len={len(v)}, head={safe_repr(list(v)[:5])})")
        elif isinstance(v, dict):
            print(f"[KV_MGR_STATE] {name}: dict(len={len(v)}, keys={list(v.keys())[:10]})")
            # If req_to_blocks, print a few entries.
            for k, item in list(v.items())[:5]:
                print(f"[KV_MGR_STATE]   {name}[{safe_repr(k)}] = {brief(item)}")
        else:
            print(f"[KV_MGR_STATE] {name}: {brief(v)}")

            # For block_pool, try dump internal free blocks.
            if name == "block_pool":
                for sub in [
                    "free_block_queue",
                    "free_blocks",
                    "null_block",
                    "all_blocks",
                    "blocks",
                    "cached_block_hash_to_block",
                ]:
                    sv = get_attr(v, sub, None)
                    if sv is not None:
                        if isinstance(sv, (list, tuple)):
                            print(f"[KV_MGR_STATE]   block_pool.{sub}: {type(sv).__name__}(len={len(sv)}, head={safe_repr(list(sv)[:8])})")
                        elif isinstance(sv, dict):
                            print(f"[KV_MGR_STATE]   block_pool.{sub}: dict(len={len(sv)}, keys={list(sv.keys())[:8]})")
                        else:
                            print(f"[KV_MGR_STATE]   block_pool.{sub}: {brief(sv)}")

                # Try methods if safe.
                for method_name in [
                    "get_num_free_blocks",
                    "get_num_used_blocks",
                    "num_free_blocks",
                ]:
                    m = get_attr(v, method_name, None)
                    if callable(m):
                        try:
                            print(f"[KV_MGR_STATE]   block_pool.{method_name}(): {safe_repr(m())}")
                        except Exception as e:
                            print(f"[KV_MGR_STATE]   block_pool.{method_name}(): <failed {type(e).__name__}: {e}>")

    print("~" * 110 + "\n")


def summarize_kv_blocks(blocks, title):
    print(f"[KV_BLOCKS] {title}: {brief(blocks)}")
    if blocks is None:
        return

    dump_obj_attrs(blocks, "KVCacheBlocks return", max_attrs=80)


def patch_method(module_name, class_name, method_name, factory, label):
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        orig = getattr(cls, method_name)
    except Exception as e:
        print(f"[PATCH MISSING] {label}: {type(e).__name__}: {e}")
        return False

    if getattr(orig, "__kv_deep_patched__", False):
        print(f"[PATCH SKIP] {label}")
        return True

    wrapper = factory(orig, label)
    wrapper.__kv_deep_patched__ = True
    setattr(cls, method_name, wrapper)
    print(f"[PATCH OK] {label}")
    return True


def scheduler_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        global GLOBAL_STEP
        GLOBAL_STEP += 1
        sid = GLOBAL_STEP

        print("\n" + "#" * 110)
        print(f"[SCHED_ENTER] step={sid} {label}")
        print("#" * 110)

        # Print scheduler visible state.
        for name in ["waiting", "running", "requests", "finished_req_ids"]:
            v = get_attr(self, name, None)
            if v is not None:
                print(f"[SCHED_STATE_BEFORE] {name}: {brief(v)}")
                if isinstance(v, (list, tuple)):
                    for i, item in enumerate(v[:8]):
                        print(f"[SCHED_STATE_BEFORE]   {name}[{i}]: {brief(item)}")
                elif isinstance(v, dict):
                    for k, item in list(v.items())[:8]:
                        print(f"[SCHED_STATE_BEFORE]   {name}[{safe_repr(k)}]: {brief(item)}")

        t0 = now_ms()
        out = orig(self, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[SCHED_EXIT] step={sid} duration_ms={dt:.3f} ret={brief(out)}")

        # Print output fields.
        for name in [
            "scheduled_new_reqs",
            "scheduled_cached_reqs",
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
                        print(f"[SCHED_OUT]   {name}[{safe_repr(k)}] = {brief(item)}")
                elif isinstance(v, (list, tuple)):
                    for i, item in enumerate(v[:12]):
                        print(f"[SCHED_OUT]   {name}[{i}] = {brief(item)}")

        print("#" * 110)
        print(f"[SCHED_DONE] step={sid}")
        print("#" * 110 + "\n")
        return out

    return wrapper


def kv_allocate_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, request, num_new_tokens, *args, **kwargs):
        global GLOBAL_ALLOC
        GLOBAL_ALLOC += 1
        aid = GLOBAL_ALLOC

        print("\n" + "-" * 110)
        print(f"[KV_ALLOC_ENTER] alloc={aid} step={GLOBAL_STEP} {label}")
        print(f"[KV_ALLOC_ENTER] num_new_tokens={num_new_tokens}")
        print(f"[KV_ALLOC_ENTER] kwargs={{{', '.join(k + '=' + brief(v) for k, v in kwargs.items())}}}")

        summarize_request(request, prefix="[KV_ALLOC_REQ_BEFORE]")
        dump_kv_manager_state(self, f"before allocate alloc={aid}")

        t0 = now_ms()
        ret = orig(self, request, num_new_tokens, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[KV_ALLOC_EXIT] alloc={aid} duration_ms={dt:.3f} ret={brief(ret)}")
        summarize_kv_blocks(ret, "allocate_slots return")
        dump_kv_manager_state(self, f"after allocate alloc={aid}")

        print("-" * 110 + "\n")
        return ret

    return wrapper


def kv_free_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, request, *args, **kwargs):
        global GLOBAL_FREE
        GLOBAL_FREE += 1
        fid = GLOBAL_FREE

        print("\n" + "!" * 110)
        print(f"[KV_FREE_ENTER] free={fid} step={GLOBAL_STEP} {label}")

        summarize_request(request, prefix="[KV_FREE_REQ]")
        dump_kv_manager_state(self, f"before free free={fid}")

        t0 = now_ms()
        ret = orig(self, request, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[KV_FREE_EXIT] free={fid} duration_ms={dt:.3f} ret={brief(ret)}")
        dump_kv_manager_state(self, f"after free free={fid}")

        print("!" * 110 + "\n")
        return ret

    return wrapper


def model_runner_prepare_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, scheduler_output, *args, **kwargs):
        print("\n" + "=" * 110)
        print(f"[PREPARE_INPUTS_ENTER] step={GLOBAL_STEP} {label}")
        print("=" * 110)

        t0 = now_ms()
        ret = orig(self, scheduler_output, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[PREPARE_INPUTS_EXIT] step={GLOBAL_STEP} duration_ms={dt:.3f} ret={brief(ret)}")

        if isinstance(ret, tuple):
            for i, item in enumerate(ret):
                print(f"[PREPARE_RET] tuple[{i}]: {brief(item)}")
                if i <= 2:
                    dump_obj_attrs(item, f"prepare return tuple[{i}]", max_attrs=100)

        print("=" * 110 + "\n")
        return ret

    return wrapper


def install_patches():
    print("=" * 110)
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
        "vllm.v1.core.kv_cache_manager",
        "KVCacheManager",
        "free",
        kv_free_wrapper,
        "V1.KVCacheManager.free",
    )

    patch_method(
        "vllm.v1.worker.gpu_model_runner",
        "GPUModelRunner",
        "_prepare_inputs",
        model_runner_prepare_wrapper,
        "V1.GPUModelRunner._prepare_inputs",
    )

    print("=" * 110)


def print_source_locations():
    print("=" * 110)
    print("[Source locations]")
    targets = [
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager"),
        ("vllm.v1.core.sched.scheduler", "Scheduler"),
        ("vllm.v1.core.sched.scheduler", "AsyncScheduler"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
    ]

    for module_name, class_name in targets:
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, class_name)
            print(f"[SRC] {module_name}.{class_name}: {inspect.getsourcefile(cls)}")
        except Exception as e:
            print(f"[SRC] {module_name}.{class_name}: missing: {type(e).__name__}: {e}")

    print("=" * 110)


def print_env_info():
    print("=" * 110)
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

    print("=" * 110)


def check_model_dir(model):
    p = Path(model)
    print("=" * 110)
    print("[Model] path:", model)
    print("[Model] exists:", p.exists())
    print("[Model] is_dir:", p.is_dir())
    if not p.exists():
        raise FileNotFoundError(model)

    for x in sorted(p.iterdir()):
        if x.is_file():
            print(f"  - {x.name:35s} {x.stat().st_size / 1024 / 1024:.3f} MB")
        else:
            print(f"  - {x.name:35s} <DIR>")
    print("=" * 110)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2",
    )
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=3)
    parser.add_argument("--num-prompts", type=int, default=4)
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

    print("=" * 110)
    print("[Run] Constructing LLM")
    print("[Run] prompts:", prompts)
    print("[Run] max_tokens:", args.max_tokens)
    print("=" * 110)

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

    print("=" * 110)
    print("[Run] Calling llm.generate()")
    print("=" * 110)

    outputs = llm.generate(prompts, sampling_params)

    print("=" * 110)
    print("[Result] Generation finished")
    print("=" * 110)

    for i, output in enumerate(outputs):
        print("=" * 110)
        print(f"[Request {i}]")
        print("[Prompt]")
        print(output.prompt)
        print("[Generated]")
        print(output.outputs[0].text)
        print("[Token IDs]")
        print(output.outputs[0].token_ids)
        print("[Finish reason]")
        print(output.outputs[0].finish_reason)

    print("=" * 110)
    print("[Done]")


if __name__ == "__main__":
    main()
