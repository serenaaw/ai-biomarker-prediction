"""Timing logs for the server log only: one line per step with its duration in seconds ("PERF <step> 1.23s").
Never logs patient data, prompts, keys, passwords or connection strings: only step names and numbers."""
import contextlib, functools, logging, threading, time

log = logging.getLogger("ummc.perf")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s PERF %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False

PROCESS_START = time.perf_counter()     # this module is imported once per server process
_ONCE, _ONCE_LOCK = set(), threading.Lock()

def record(step, seconds, note=""):
    log.info("%s %.2fs%s", step, seconds, f" ({note})" if note else "")

@contextlib.contextmanager
def timed(step, note=""):
    t = time.perf_counter()
    try:
        yield
    finally:
        record(step, time.perf_counter() - t, note)

def timed_fn(step):
    """Decorator: log how long each call of the function takes."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            with timed(step):
                return fn(*a, **kw)
        return wrapper
    return deco

def once(step):
    """Log the time since the server process started, the first time `step` happens in this process."""
    with _ONCE_LOCK:
        if step in _ONCE:
            return
        _ONCE.add(step)
    record(step, time.perf_counter() - PROCESS_START, "since server start")
