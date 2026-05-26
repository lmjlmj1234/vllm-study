import os
import sys
import time
import argparse
import functools
import importlib
import inspect
from pathlib import Path


# ============================================================
# Env must be set before importing vLLM.
# ============================================================

os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


STEP_ID = 0
ALLOC_ID = 0


def now_ms():
    return time.time() * 1000.0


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


def summarize_list_like(x, max_items=5):
    try:
        n = len(x)
    except Exception:
        return f"{type(x).__name__}(len=?)"

    items = []
    try:
        for i, item in enumerate(x):
            if i >= max_items:
                items.append("...")
                break
            items.append(summarize_obj_brief(item))
    except Exception:
        pass

    return f"{type(x).__name__}(len={n}, items=[{', '.join(items)}])"


def summarize_obj_brief(obj):
    if is_simple(obj):
        return safe_repr(obj)

    if isinstance(obj, (list, tuple)):
        return summarize_list_like(obj, max_items=3)

    if isinstance(obj, dict):
        return f"dict(len={len(obj)}, keys={list(obj.keys())[:5]})"

    # Common request-like fields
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
        "max_tokens",
    ]:
        v = get_attr(obj, name, None)
        if v is not None and is_simple(v):
            fields.append(f"{name}={v}")

    if fields:
        return f"{type(obj).__name__}({', '.join(fields)})"

    return type(obj).__name__


def dump_public_attrs(obj, title, max_attrs=80, max_value_len=260):
    print(f"[DUMP] {title}: type={type(obj).__module__}.{type(obj).__name__}")

    names = []
    try:
        names = [n for n in dir(obj) if not n.startswith("_")]
    except Exception as e:
        print(f"[DUMP]   dir failed: {e}")
        return

    count = 0
    for name in names:
        if count >= max_attrs:
            print(f"[DUMP]   ... attrs truncated after {max_attrs}")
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
            print(f"[DUMP]   {name}: {safe_repr(v, max_value_len)}")
        elif isinstance(v, (list, tuple)):
            print(f"[DUMP]   {name}: {summarize_list_like(v)}")
        elif isinstance(v, dict):
            keys = list(v.keys())[:8]
            print(f"[DUMP]   {name}: dict(len={len(v)}, keys={keys})")
        else:
            print(f"[DUMP]   {name}: {summarize_obj_brief(v)}")

        count += 1


def summarize_request(req):
    print(f"[REQ] type={type(req).__module__}.{type(req).__name__}")

    interesting = [
        "request_id",
        "req_id",
        "id",
        "status",
        "arrival_time",
        "num_computed_tokens",
        "num_tokens",
        "num_prompt_tokens",
        "num_output_tokens",
        "num_cached_tokens",
        "prompt_token_ids",
        "all_token_ids",
        "output_token_ids",
        "sampling_params",
    ]

    for name in interesting:
        v = get_attr(req, name, None)
        if v is None:
            continue

        if isinstance(v, (list, tuple)):
            print(f"[REQ]   {name}: {type(v).__name__}(len={len(v)}, head={list(v)[:12]})")
        elif is_simple(v):
            print(f"[REQ]   {name}: {safe_repr(v)}")
        else:
            print(f"[REQ]   {name}: {summarize_obj_brief(v)}")

    # Try common methods/properties.
    for method_name in [
        "get_num_new_tokens",
        "get_num_computed_tokens",
        "get_num_tokens",
        "get_token_ids",
    ]:
        m = get_attr(req, method_name, None)
        if callable(m):
            try:
                print(f"[REQ]   {method_name}(): {safe_repr(m())}")
            except Exception as e:
                print(f"[REQ]   {method_name}(): <failed {type(e).__name__}: {e}>")


def summarize_kv_blocks(blocks, title):
    print(f"[KV] {title}: {summarize_obj_brief(blocks)}")
    if blocks is None:
        return

    for name in [
        "blocks",
        "block_ids",
        "token_ids",
        "num_blocks",
        "block_hashes",
        "new_blocks",
        "cached_blocks",
        "computed_blocks",
    ]:
        v = get_attr(blocks, name, None)
        if v is None:
            continue

        if isinstance(v, (list, tuple)):
            print(f"[KV]   {name}: {type(v).__name__}(len={len(v)}, head={list(v)[:16]})")
        elif isinstance(v, dict):
            print(f"[KV]   {name}: dict(len={len(v)}, keys={list(v.keys())[:8]})")
        else:
            print(f"[KV]   {name}: {safe_repr(v)}")


def summarize_scheduler_output(out):
    print("[SCHED_OUT] =====================================================")
    dump_public_attrs(out, "SchedulerOutput", max_attrs=100)

    # Try common fields in vLLM V1.
    candidate_names = [
        "scheduled_new_reqs",
        "scheduled_cached_reqs",
        "scheduled_running_reqs",
        "scheduled_spec_decode_tokens",
        "num_scheduled_tokens",
        "total_num_scheduled_tokens",
        "scheduled_req_ids",
        "finished_req_ids",
        "free_encoder_input_ids",
        "structured_output_request_ids",
        "grammar_bitmask",
    ]

    for name in candidate_names:
        v = get_attr(out, name, None)
        if v is None:
            continue

        print(f"[SCHED_OUT_FIELD] {name}: {summarize_obj_brief(v)}")

        if isinstance(v, dict):
            for k, item in list(v.items())[:10]:
                print(f"[SCHED_OUT_FIELD]   key={safe_repr(k)} value={summarize_obj_brief(item)}")
        elif isinstance(v, (list, tuple)):
            for i, item in enumerate(v[:10]):
                print(f"[SCHED_OUT_FIELD]   [{i}] {summarize_obj_brief(item)}")

    print("[SCHED_OUT] =====================================================")


def patch_method(module_name, class_name, method_name, wrapper_factory, label):
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        orig = getattr(cls, method_name)
    except Exception as e:
        print(f"[PATCH MISSING] {label}: {type(e).__name__}: {e}")
        return False

    if getattr(orig, "__deep_dive_patched__", False):
        print(f"[PATCH SKIP] {label} already patched")
        return True

    wrapper = wrapper_factory(orig, label)
    wrapper.__deep_dive_patched__ = True
    setattr(cls, method_name, wrapper)
    print(f"[PATCH OK] {label}")
    return True


def scheduler_schedule_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        global STEP_ID
        STEP_ID += 1
        sid = STEP_ID

        print("\n" + "#" * 110)
        print(f"[SCHED_ENTER] step={sid} pid={os.getpid()} {label}")
        print("#" * 110)

        # Before schedule: dump scheduler queue/running info if visible.
        for name in [
            "waiting",
            "running",
            "swapped",
            "waiting_for_remote_kv",
            "requests",
            "finished_req_ids",
        ]:
            v = get_attr(self, name, None)
            if v is not None:
                if isinstance(v, (list, tuple)):
                    print(f"[SCHED_STATE_BEFORE] {name}: {type(v).__name__}(len={len(v)})")
                    for i, item in enumerate(v[:8]):
                        print(f"[SCHED_STATE_BEFORE]   {name}[{i}] = {summarize_obj_brief(item)}")
                elif isinstance(v, dict):
                    print(f"[SCHED_STATE_BEFORE] {name}: dict(len={len(v)}, keys={list(v.keys())[:10]})")
                else:
                    print(f"[SCHED_STATE_BEFORE] {name}: {summarize_obj_brief(v)}")

        t0 = now_ms()
        out = orig(self, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[SCHED_EXIT] step={sid} duration_ms={dt:.3f} ret={summarize_obj_brief(out)}")
        summarize_scheduler_output(out)

        print("#" * 110)
        print(f"[SCHED_DONE] step={sid}")
        print("#" * 110 + "\n")
        return out

    return wrapper


def kv_allocate_slots_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, request, num_new_tokens, *args, **kwargs):
        global ALLOC_ID
        ALLOC_ID += 1
        aid = ALLOC_ID

        print("-" * 100)
        print(f"[KV_ALLOC_ENTER] alloc={aid} step={STEP_ID} pid={os.getpid()} {label}")
        print(f"[KV_ALLOC_ENTER] num_new_tokens={num_new_tokens}")
        print(f"[KV_ALLOC_ENTER] kwargs={{{', '.join([k + '=' + summarize_obj_brief(v) for k, v in kwargs.items()])}}}")

        summarize_request(request)

        t0 = now_ms()
        ret = orig(self, request, num_new_tokens, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[KV_ALLOC_EXIT] alloc={aid} duration_ms={dt:.3f} ret={summarize_obj_brief(ret)}")
        summarize_kv_blocks(ret, "allocate_slots return")
        print("-" * 100)
        return ret

    return wrapper


def model_runner_prepare_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, scheduler_output, *args, **kwargs):
        print("\n" + "=" * 100)
        print(f"[PREPARE_INPUTS_ENTER] step={STEP_ID} pid={os.getpid()} {label}")
        print("=" * 100)

        print("[PREPARE_INPUTS] scheduler_output summary before prepare:")
        summarize_scheduler_output(scheduler_output)

        t0 = now_ms()
        ret = orig(self, scheduler_output, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[PREPARE_INPUTS_EXIT] step={STEP_ID} duration_ms={dt:.3f} ret={summarize_obj_brief(ret)}")

        if isinstance(ret, tuple):
            for i, item in enumerate(ret):
                print(f"[PREPARE_INPUTS_RET] tuple[{i}]: {summarize_obj_brief(item)}")
                if i < 4:
                    dump_public_attrs(item, f"prepare_ret[{i}]", max_attrs=40)

        print("=" * 100 + "\n")
        return ret

    return wrapper


def model_runner_execute_wrapper(orig, label):
    @functools.wraps(orig)
    def wrapper(self, scheduler_output, *args, **kwargs):
        print("\n" + "=" * 100)
        print(f"[MODEL_EXEC_ENTER] step={STEP_ID} pid={os.getpid()} {label}")
        print("=" * 100)

        t0 = now_ms()
        ret = orig(self, scheduler_output, *args, **kwargs)
        dt = now_ms() - t0

        print(f"[MODEL_EXEC_EXIT] step={STEP_ID} duration_ms={dt:.3f} ret={summarize_obj_brief(ret)}")
        print("=" * 100 + "\n")
        return ret

    return wrapper


def install_patches():
    print("=" * 100)
    print("[Install patches]")

    # Scheduler paths. Your trace showed vllm.v1.core.sched.scheduler.AsyncScheduler.
    patch_method(
        "vllm.v1.core.sched.scheduler",
        "Scheduler",
        "schedule",
        scheduler_schedule_wrapper,
        "V1.Scheduler.schedule",
    )
    patch_method(
        "vllm.v1.core.sched.scheduler",
        "AsyncScheduler",
        "schedule",
        scheduler_schedule_wrapper,
        "V1.AsyncScheduler.schedule",
    )
    patch_method(
        "vllm.v1.core.scheduler",
        "Scheduler",
        "schedule",
        scheduler_schedule_wrapper,
        "V1.SchedulerAlt.schedule",
    )

    # KV cache manager.
    patch_method(
        "vllm.v1.core.kv_cache_manager",
        "KVCacheManager",
        "allocate_slots",
        kv_allocate_slots_wrapper,
        "V1.KVCacheManager.allocate_slots",
    )

    # GPU model runner.
    patch_method(
        "vllm.v1.worker.gpu_model_runner",
        "GPUModelRunner",
        "_prepare_inputs",
        model_runner_prepare_wrapper,
        "V1.GPUModelRunner._prepare_inputs",
    )
    patch_method(
        "vllm.v1.worker.gpu_model_runner",
        "GPUModelRunner",
        "execute_model",
        model_runner_execute_wrapper,
        "V1.GPUModelRunner.execute_model",
    )

    print("=" * 100)


def print_source_locations():
    print("=" * 100)
    print("[Source locations]")
    targets = [
        ("vllm.v1.core.sched.scheduler", "Scheduler"),
        ("vllm.v1.core.sched.scheduler", "AsyncScheduler"),
        ("vllm.v1.core.kv_cache_manager", "KVCacheManager"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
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
    print("[Env] VLLM_ENABLE_V1_MULTIPROCESSING:", os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "<not set>"))

    try:
        import torch
        print("[Env] torch:", torch.__version__)
        print("[Env] torch.cuda.is_available:", torch.cuda.is_available())
        print("[Env] torch.version.cuda:", torch.version.cuda)
        if torch.cuda.is_available():
            print("[Env] GPU:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("[Env] torch check failed:", repr(e))

    try:
        import vllm
        print("[Env] vllm:", vllm.__version__)
        print("[Env] vllm file:", vllm.__file__)
    except Exception as e:
        print("[Env] vllm check failed:", repr(e))

    print("=" * 100)


def check_model_dir(model_path):
    p = Path(model_path)
    print("=" * 100)
    print("[Model] path:", model_path)
    print("[Model] exists:", p.exists())
    print("[Model] is_dir:", p.is_dir())
    if not p.exists():
        raise FileNotFoundError(model_path)

    for x in sorted(p.iterdir()):
        if x.is_file():
            print(f"  - {x.name:35s} {x.stat().st_size / 1024 / 1024:.3f} MB")
        else:
            print(f"  - {x.name:35s} <DIR>")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/e/llm-amd-gpu-inference-optimization/local_distilgpt2",
    )
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--num-prompts", type=int, default=4)
    args = parser.parse_args()

    print_env_info()
    check_model_dir(args.model)

    # Install before creating LLM.
    install_patches()
    print_source_locations()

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
