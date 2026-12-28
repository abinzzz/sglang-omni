"""Keep the LM thread of our own server on the core P44_PIN. Other threads and processes are not touched."""
import functools, os, threading


def pin(runner_class):
    core = os.environ.get("P44_PIN")
    if not core:
        return
    before, pinned = runner_class.before_prefill, set()

    @functools.wraps(before)
    def before_prefill(self, *args):
        thread = threading.get_native_id()
        if thread not in pinned:
            os.sched_setaffinity(thread, {int(core)})
            pinned.add(thread)
            print(f"P44_PIN: LM thread {thread} on cores {sorted(os.sched_getaffinity(thread))}", flush=True)
        return before(self, *args)

    runner_class.before_prefill = before_prefill
