"""Process-level chores: logging without a console, one instance at a time, visible fatal errors."""
import os
import sys
import time

_headless = False
MAX_LOG_BYTES = 1_000_000


def setup_logging(log_path):
    """Under pythonw there is no console: add prints to a log file. Either way, print UTF-8."""
    global _headless
    if sys.stdout is None or sys.stderr is None:
        _headless = True
        try:
            if os.path.getsize(log_path) > MAX_LOG_BYTES:
                os.replace(log_path, log_path + ".old")
        except OSError:
            pass  # no log yet, or a running copy still holds it
        log = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
        log.write(time.strftime("\n=== started %Y-%m-%d %H:%M:%S ===\n"))
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def fatal(message):
    """Exit with an error the user can actually see, console or not."""
    print(message)
    if _headless:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "Thanos", 0x10)
        except Exception:
            pass
    sys.exit(1)


def _script_arg(cmdline):
    """The script in a Python command line, or None for python -m / -c / interactive."""
    args = iter(cmdline[1:])
    for arg in args:
        if arg in ("-X", "-W"):  # these take a value
            next(args, None)
        elif arg in ("-m", "-c"):
            return None
        elif not arg.startswith("-"):
            return arg
    return None


def _runs_script(proc, script_path):
    """True if proc is a Python interpreter whose script is exactly script_path."""
    if not (proc.info["name"] or "").lower().startswith("python"):
        return False
    script = _script_arg(proc.info["cmdline"] or [])
    if script is None or os.path.basename(script).lower() != os.path.basename(script_path).lower():
        return False
    if not os.path.isabs(script):
        script = os.path.join(proc.cwd(), script)
    return os.path.normcase(os.path.realpath(script)) == os.path.normcase(os.path.realpath(script_path))


def replace_running_instance(script_path):
    """Only one process can own the webcam: stop any previous Thanos before taking over."""
    try:
        import psutil
    except ImportError:
        return
    me = psutil.Process()
    ours = {me.pid} | {p.pid for p in me.parents()}  # the venv launcher is our parent
    old = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["pid"] not in ours and _runs_script(proc, script_path):
                old.append(proc)
        except (psutil.Error, OSError):
            continue
    for proc in old:
        print(f"Stopping previous Thanos (pid {proc.pid})")
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if old:
        psutil.wait_procs(old, timeout=5)
        time.sleep(1.0)  # give the camera driver a moment to release the device
