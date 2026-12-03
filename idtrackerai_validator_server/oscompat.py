"""What differs when the server runs on Windows instead of Linux.

The Unix modules and calls the server uses (fcntl.flock, process groups, sh, /proc, find)
do not exist on Windows; these helpers do the same with what Windows has, and the same as
before on Linux / macOS:

- lock / unlock: an exclusive lock on an open file (fcntl.flock; msvcrt.locking of its
  first byte on Windows, a mandatory lock: lock a separate lock file, never one written
  through another handle).
- new_session(): Popen keyword arguments starting a process in its own session
  (start_new_session; CREATE_NEW_PROCESS_GROUP on Windows), so it survives the server and
  can be stopped with its children.
- kill_tree(pid, sig): the process group of such a process (os.killpg; on Windows the
  process and its descendants, with psutil).
- end_tree(process, grace): stop such a process and whatever is left of its group, for sure.
- with_exit_code(cmd): cmd as a command line appending "[exit code N]" to its output
  (sh -c; a python wrapper on Windows).
- posix_relpath: os.path.relpath with "/" separators (experiment names are always
  written with "/", e.g. FlyHostel1/6X/2023-08-31_13-00-00).
- find_tool(name, env_var): an executable such as rclone / ffmpeg: $env_var, else PATH, else
  the server's own conda env (on Windows conda-forge puts them in Library\bin, which is on
  PATH only after `conda activate`). add_env_to_path() (Windows) puts those folders first in
  this process's PATH, so that every child process finds them too.
- username(): $USER, else getpass.getuser() (Windows has %USERNAME%, no $USER), else "".
  Home folders: os.path.expanduser("~") (USERPROFILE on Windows), never $HOME.
"""
import os
import shlex
import signal
import sys
import time

IS_WINDOWS = os.name == "nt"


def username():
    """$USER, else the login name getpass finds (LOGNAME / USERNAME / the password database), else ""."""
    name = os.environ.get("USER")
    if name:
        return name
    try:
        import getpass
        return getpass.getuser()
    except Exception:  # no variable and no pwd module (Windows) / no passwd entry (containers)
        return ""
SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)
HAS_PROC = os.path.isdir("/proc/self")

if IS_WINDOWS:
    import msvcrt
    import subprocess
else:
    import fcntl


def lock(handle, blocking=True):
    """Exclusive lock on an open file; OSError when not blocking and held elsewhere."""
    if not IS_WINDOWS:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    handle.seek(0)
    while True:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            if not blocking:
                raise
            time.sleep(0.05)


def unlock(handle):
    if not IS_WINDOWS:
        fcntl.flock(handle, fcntl.LOCK_UN)
        return
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def new_session():
    """Popen keyword arguments: the process in its own session / process group."""
    if IS_WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(pid, sig=signal.SIGTERM):
    """Signal the process group of pid (started with new_session()); on Windows terminate pid
    and its descendants. ProcessLookupError when pid is gone."""
    if not IS_WINDOWS:
        os.killpg(os.getpgid(pid), sig)
        return
    import psutil
    try:
        parent = psutil.Process(pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        raise ProcessLookupError(pid)
    except psutil.Error as error:
        raise PermissionError(str(error))
    for process in processes:
        try:
            process.kill() if sig == SIGKILL else process.terminate()
        except psutil.Error:
            pass


def end_tree(process, grace=10):
    """End a Popen started with new_session() and every process left in its group, also when the
    process itself has exited already: SIGTERM, then SIGKILL after `grace` seconds. Nothing when
    none is left. Never waits for ever (a process stuck in the kernel cannot be killed)."""
    if IS_WINDOWS:
        if process.poll() is None:
            try:
                kill_tree(process.pid, SIGKILL)
                process.wait(grace)
            except (OSError, subprocess.TimeoutExpired):
                pass
        return
    # the group keeps the number of its first process for as long as one of them is alive
    for sig, seconds in ((signal.SIGTERM, grace), (SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                process.poll()             # reaps it: a zombie still counts as one of the group
                os.killpg(process.pid, 0)
                time.sleep(0.05)
        except OSError:                    # none left
            process.poll()
            return


class ProcessSnapshot:
    """A psutil.Process with an `info` dict of its own (see process_iter); every other
    attribute is the Process's."""
    __slots__ = ("process", "info")

    def __init__(self, process, info):
        self.process, self.info = process, info

    def __getattr__(self, name):
        return getattr(self.process, name)

    def __repr__(self):
        return f"ProcessSnapshot({self.process!r}, {self.info!r})"


def process_iter(attrs):
    """psutil.process_iter(attrs) without its shared `info`: psutil (>= 5.9 / 6, here 7.2) keeps
    the Process objects of process_iter between calls and process_iter(attrs) sets their `.info`
    in place, so another thread listing processes with other attrs replaced the dict a caller was
    still reading (KeyError 'ppid' in the Data collector's Running now, 2026-12-01). Yields
    ProcessSnapshot objects whose `info` (as_dict, None where access is denied) is theirs alone;
    processes gone while listed are skipped."""
    import psutil
    for process in psutil.process_iter():
        try:
            info = process.as_dict(attrs=list(attrs), ad_value=None)
        except psutil.NoSuchProcess:
            continue
        except psutil.Error:
            info = dict.fromkeys(attrs)
            info["pid"] = process.pid
        yield ProcessSnapshot(process, info)


def outermost(processes):
    """The processes whose parent is not among them (the wrapper of a run, not its children).
    A missing / unreadable ppid counts as a parent outside; when every process has its parent
    among them (pid reuse making a cycle) they are all returned rather than none."""
    pids = {p.pid for p in processes}
    top = [p for p in processes if (p.info or {}).get("ppid") not in pids]
    return top or list(processes)


_EXIT_CODE_WRAPPER = (
    "import subprocess, sys\n"
    "try:\n"
    "    rc = subprocess.call(sys.argv[1:])\n"
    "except OSError as error:\n"
    "    print(error, flush=True)\n"
    "    rc = 127\n"
    "print(flush=True)\n"
    "print('[exit code %d]' % rc, flush=True)\n"
)


def with_exit_code(cmd):
    """argv running cmd and then writing "\\n[exit code N]" to the same output."""
    if IS_WINDOWS:
        return [sys.executable, "-c", _EXIT_CODE_WRAPPER, *cmd]
    line = " ".join(shlex.quote(part) for part in cmd)
    return ["sh", "-c", f'{line}; rc=$?; echo; echo "[exit code $rc]"']


def posix_relpath(path, start=os.curdir):
    return os.path.relpath(path, start).replace(os.sep, "/")


def to_posix(path):
    """A relative path with "/" separators (no-op on Linux)."""
    return path.replace("\\", "/") if IS_WINDOWS else path


def env_bin_dirs(prefix=None):
    """Folders of a conda env holding executables and DLLs, in `conda activate`'s order."""
    prefix = sys.prefix if prefix is None else prefix
    if IS_WINDOWS:
        return [prefix, os.path.join(prefix, "Library", "mingw-w64", "bin"),
                os.path.join(prefix, "Library", "usr", "bin"), os.path.join(prefix, "Library", "bin"),
                os.path.join(prefix, "Scripts"), os.path.join(prefix, "bin")]
    return [os.path.join(prefix, "bin")]


def add_env_to_path():
    """Windows: the server's env folders first in PATH (as `conda activate`), unless there already.

    The server may be started without activating its env (a shortcut, the console script's full
    path): rclone.exe / ffmpeg.exe in <env>\Library\bin and the DLLs next to them would not be
    found by this process nor by its children (flyhostel runs "ffmpeg" by name). Nothing on Linux.
    """
    if not IS_WINDOWS:
        return
    current = os.environ.get("PATH", "")
    known = {os.path.normcase(os.path.normpath(p)) for p in current.split(os.pathsep) if p}
    missing = [d for d in env_bin_dirs() if os.path.isdir(d) and os.path.normcase(os.path.normpath(d)) not in known]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + ([current] if current else []))


def find_tool(name, env_var=None):
    """Command to run the executable `name`: $env_var when set, else the one on PATH, else the one
    in the server's conda env (bin/; on Windows Library\bin, Scripts, ...), else `name` itself
    (fails when run, with "not found")."""
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    import shutil
    found = shutil.which(name)
    if found:
        return found if IS_WINDOWS else name
    for folder in env_bin_dirs():
        for candidate in ([name + ".exe", name] if IS_WINDOWS else [name]):
            path = os.path.join(folder, candidate)
            if os.path.isfile(path):
                return path
    return name


def env_executable(prefix, name):
    """An executable of a conda env: <prefix>/bin/<name>, on Windows <prefix>\\Scripts\\<name>.exe."""
    if IS_WINDOWS:
        return os.path.join(prefix, "Scripts", name + ".exe")
    return os.path.join(prefix, "bin", name)


def env_path(prefix, path=None):
    """PATH with a conda env's executables first (bin/; on Windows the env, Scripts and Library\\bin)."""
    path = os.environ.get("PATH", "") if path is None else path
    return os.pathsep.join(env_bin_dirs(prefix) + [path])
