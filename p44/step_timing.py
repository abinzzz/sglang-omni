"""Time every PersonaPlex LM step of a live call on the CPU and on the GPU. Only active when P44_STEPS names an output file.

launch_ms: Python from before_prefill until the backbone and text sampling are launched. gpu_ms: the same span on the GPU.
rest_launch_ms and rest_gpu_ms: Depformer and frame, up to the read back of the codes, which waits for the GPU.
gc_ms: Python garbage collection inside the step. idle_ms: time since the previous step ended.
core, core_mhz: where the thread runs at the end of the launch, and the clock of that core.
With P44_STACKS=1 a second thread looks every 2 ms where the LM thread is. Slow steps (53 ms or more) and every 25th step get
"stacks": the innermost frames with the number of looks. Such a run is slower and no timing of it counts.
"""
import atexit, collections, functools, gc, json, os, sys, threading, time

import torch


def install(runner_class):
    path = os.environ.get("P44_STEPS")
    if not path:
        return
    out = open(path, "a", buffering=1)
    atexit.register(out.close)
    state = {"end": None, "gc": [], "gc_start": 0.0, "thread": None}

    def on_gc(phase, info):
        if threading.get_ident() != state["thread"]:
            return
        if phase == "start":
            state["gc_start"] = time.perf_counter()
        else:
            state["gc"].append((info["generation"], (time.perf_counter() - state["gc_start"]) * 1e3))

    gc.callbacks.append(on_gc)
    looks, active = [], threading.Event()

    def look():
        while active.wait():
            frame, stack = sys._current_frames().get(state["thread"]), []
            while frame is not None and len(stack) < 8:
                code = frame.f_code
                stack.append(f"{'/'.join(code.co_filename.split('/')[-2:])}:{frame.f_lineno}:{code.co_name}")
                frame = frame.f_back
            looks.append(" < ".join(stack))
            time.sleep(0.002)

    stacks = os.environ.get("P44_STACKS") == "1"
    if stacks:
        threading.Thread(target=look, daemon=True).start()

    def core():
        number = int(open(f"/proc/self/task/{threading.get_native_id()}/stat").read().rsplit(")", 1)[1].split()[36])
        if os.environ.get("P44_CLOCK") != "1":  # the reading itself can take 20 ms on a core that was not read for a while
            return number, None
        try:
            return number, int(open(f"/sys/devices/system/cpu/cpu{number}/cpufreq/scaling_cur_freq").read()) / 1e3
        except OSError:
            return number, None

    count = [0]
    before, after = runner_class.before_prefill, runner_class.post_prefill

    def event():
        mark = torch.cuda.Event(enable_timing=True)
        mark.record()
        return mark

    @functools.wraps(before)
    def before_prefill(self, forward_batch, schedule_batch, requests):
        state["thread"], state["gc"] = threading.get_ident(), []
        looks.clear()
        if stacks:
            active.set()
        state["start"], state["gpu_start"], state["cpu_start"] = time.perf_counter(), event(), time.thread_time()
        return before(self, forward_batch, schedule_batch, requests)

    @functools.wraps(after)
    def post_prefill(self, result, forward_batch, schedule_batch, requests):
        launched, gpu_launched, cpu_launched = time.perf_counter(), event(), time.thread_time()
        active.clear()
        seen, (number, mhz) = collections.Counter(looks), core()
        value = after(self, result, forward_batch, schedule_batch, requests)
        gpu_end = event()
        gpu_end.synchronize()
        end = time.perf_counter()
        count[0] += 1
        slow = (end - state["start"]) * 1e3 >= 53
        extra = {"stacks": seen.most_common(40)} if stacks and (slow or count[0] % 25 == 0) else {}
        out.write(json.dumps({"core": number, "core_mhz": mhz, **extra,
            "time": time.time(), "requests": len(requests), "rows": int(forward_batch.input_ids.shape[0]),
            "idle_ms": None if state["end"] is None else (state["start"] - state["end"]) * 1e3,
            "launch_ms": (launched - state["start"]) * 1e3, "launch_cpu_ms": (cpu_launched - state["cpu_start"]) * 1e3,
            "gpu_ms": state["gpu_start"].elapsed_time(gpu_launched),
            "rest_launch_ms": (end - launched) * 1e3, "rest_gpu_ms": gpu_launched.elapsed_time(gpu_end),
            "gc_ms": sum(ms for _, ms in state["gc"]), "gc_generations": [g for g, _ in state["gc"]]}) + "\n")
        state["end"] = end
        return value

    runner_class.before_prefill, runner_class.post_prefill = before_prefill, post_prefill
