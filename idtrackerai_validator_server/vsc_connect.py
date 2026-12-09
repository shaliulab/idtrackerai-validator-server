"""Data collector, Send to VSC: "Connect to VSC", one ssh connection to the VSC approved once with the
KU Leuven two-factor authentication and reused by every check and send for some hours.

Why: logging in to the KU Leuven VSC (login.hpc.kuleuven.be) needs multi-factor authentication. Once
the VSC firewall lets this computer in, ssh shows a link (keyboard-interactive: the VSC's sshd sends
it as the text of an authentication prompt) to open in a browser and approve in the KU Leuven
authenticator app; the login goes on once it is approved (docs.vscentrum.be, "MFA login",
"firewall"; without an ssh agent, "each new connection will require multi-factor authentication").
The server's BatchMode ssh can show nothing, so every send failed as "auth".

So the server starts, on request, an ssh ControlMaster (`ssh -f -N -M`, ControlPersist) in a pty of
its own (keyboard-interactive prompts are read from the terminal, /dev/tty), reads what ssh prints,
and gives it to the page: the links in it (opened from the page, also on a phone), and a prompt
waiting for an answer, if any (`respond`: Enter or a text, never kept or logged). When ssh goes to
the background after the login (-f), the master's socket is there: `connected`, until
`persist_hours` later (`ssh -O exit` then; ControlPersist ends it too when it is idle that long).
Every ssh of vsc_send.py (check, rsync's -e) uses the socket (`mux_options`: ControlMaster=no,
ControlPath): no new login. Without master they connect as before (BatchMode: no prompt).

The socket (`vsc-<12 hex of the destination>`) and `state.json` (dest, connected_at, until) live in
$VSC_CONTROL_DIR (lab_paths; default $XDG_RUNTIME_DIR/idtv-vsc, else /tmp/idtv-vsc-<uid>; made 0700,
owned by the server's user). A unix socket path holds ~104 bytes and ssh first binds
"<ControlPath>.<16 random characters>": v1.23.0's ~/.cache/…/vsc-ssh/<40-char %C> failed with
"unix_listener: … too long for Unix domain socket", so the full length (+ `SSH_TEMP_SUFFIX`) is checked
before ssh runs (`control_dir`, `control_path`: Unavailable with what to set). Windows' OpenSSH has no
ControlMaster: there Connect to VSC fails at once saying so, and sends use no socket. Under
systemd the master runs in a transient scope (`systemd-run --user --scope`), outside the server's
unit: a server restart (an update) does not cut it. Nothing is written in ~/.ssh or on the VSC.

What was assumed, not seen (we cannot log in to the VSC here): the prompt text contains an http(s)
link; the login then either goes on alone once approved or waits for Enter / a text, both handled.
A host key ssh does not know is refused (StrictHostKeyChecking=yes), as with BatchMode.
"""
import hashlib
import json
import logging
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time

from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

CONTROL_DIR = lab_paths.VSC_CONTROL_DIR
APPROVE_TIMEOUT_S = 300          # from Connect to the end of the login (approving the link included)
SOCKET_MAX = 100                 # unix socket paths: 108 bytes on Linux, 104 on macOS
SSH_TEMP_SUFFIX = 18             # ssh binds the master to "<ControlPath>.<16 random characters>" first
SOCKET_NAME_EXAMPLE = "vsc-" + "0" * 12
CONTROL_EXPLICIT = lab_paths.VSC_CONTROL_DIR_SET
CONTROL_FALLBACK = lab_paths.VSC_CONTROL_FALLBACK
WINDOWS_TEXT = ("Connect to VSC is not available on Windows: Windows' OpenSSH cannot share one ssh connection "
                "(ControlMaster). Send to VSC still works with an ssh key the VSC accepts without a two-factor "
                "approval, or run the pull command on the VSC.")
OUTPUT_MAX = 6000                # characters of ssh's output kept (for the page)
MAX_HOURS = 24

LINK_RE = re.compile(r"https?://[^\s<>\"'`]+")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
SECRET_RE = re.compile(r"(BEGIN|END) .*(KEY|CERTIFICATE)|ssh-(rsa|ed25519|dss)(-cert-v01@openssh\.com)?\s+AAAA|AAAA[0-9A-Za-z+/]{40,}")


# ---- where the socket lives ---------------------------------------------------------------------------

class Unavailable(RuntimeError):
    """Connect to VSC cannot work here (Windows' ssh, a socket path too long, a folder not ours)."""


def _ensure(folder):
    os.makedirs(folder, mode=0o700, exist_ok=True)
    info = os.lstat(folder)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise Unavailable(f"{folder} is not a folder of this user: not used for the VSC connection "
                          "(set $VSC_CONTROL_DIR to a private folder)")
    if info.st_mode & 0o077:
        os.chmod(folder, 0o700)
    return folder


def _fits(folder):
    return len(os.path.join(folder, SOCKET_NAME_EXAMPLE)) + SSH_TEMP_SUFFIX <= SOCKET_MAX and " " not in folder


def control_dir():
    """The private folder of the ControlMaster socket (0700, ours); made when missing. Raises
    Unavailable when Connect to VSC cannot work here, with what to do."""
    if os.name == "nt":
        raise Unavailable(WINDOWS_TEXT)
    candidates = [CONTROL_DIR]
    if not CONTROL_EXPLICIT and CONTROL_FALLBACK != CONTROL_DIR:
        candidates.append(CONTROL_FALLBACK)
    problems = []
    for folder in candidates:
        if not _fits(folder):
            problems.append(f"{folder} is too long for a unix socket ({len(folder)} characters: at most "
                            f"{SOCKET_MAX - SSH_TEMP_SUFFIX - len(SOCKET_NAME_EXAMPLE) - 1}, without spaces)")
            continue
        parent = os.path.dirname(folder.rstrip(os.sep)) or os.sep
        if not os.path.isdir(folder) and not os.access(parent, os.W_OK | os.X_OK):
            problems.append(f"cannot make {folder}")
            continue
        try:
            return _ensure(folder)
        except Unavailable as error:
            problems.append(str(error))
        except OSError as error:
            problems.append(f"cannot use {folder}: {error}")
    raise Unavailable("Connect to VSC needs a short private folder for its ssh socket: " + "; ".join(problems)
                      + ". Set $VSC_CONTROL_DIR (e.g. /tmp/idtv-vsc) in the server's environment.")


def socket_name(dest):
    """Short name of the socket of `dest` (ssh's %C is 40 characters)."""
    return "vsc-" + hashlib.sha1(dest.encode()).hexdigest()[:12]


def control_path(config):
    """Path of the ControlMaster socket of `config`'s destination (Unavailable when it cannot work)."""
    path = os.path.join(control_dir(), socket_name(_dest(config)))
    if len(path) + SSH_TEMP_SUFFIX > SOCKET_MAX:          # control_dir checked it; never hand ssh a longer one
        raise Unavailable(f"{path} is too long for a unix socket: set $VSC_CONTROL_DIR to a shorter folder")
    return path


def mux_options(config=None):
    """ssh options using the connection of Connect to VSC when there is one (never starting one); none
    when Connect to VSC cannot work here (ssh then logs in alone, as before)."""
    if config is None:
        from idtrackerai_validator_server.vsc_send import settings
        config = settings()
    try:
        path = control_path(config)
    except (Unavailable, OSError) as error:
        logger.debug("No VSC connection sharing: %s", error)
        return []
    return ["-o", "ControlMaster=no", "-o", f"ControlPath={path}"]


def _state_file():
    try:
        return os.path.join(control_dir(), "state.json")
    except Unavailable:
        return os.path.join(tempfile.gettempdir(), "idtv-vsc-unavailable", "state.json")    # never read


def _read_state():
    try:
        with open(_state_file()) as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(data):
    path = _state_file()
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as handle:
        json.dump(data, handle)
    os.replace(tmp, path)


def _clear_state():
    try:
        os.unlink(_state_file())
    except OSError:
        pass


def _dest(config):
    return f"{config['user']}@{config['host']}" if config.get("user") else config["host"]


def hours_of(config):
    try:
        return max(1, min(MAX_HOURS, int(str(config.get("persist_hours") or lab_paths.VSC_PERSIST_HOURS))))
    except ValueError:
        return 8


# ---- the master ------------------------------------------------------------------------------------------

def master_alive(config):
    """pid of the ControlMaster of `config`'s destination, or None."""
    options = mux_options(config)
    if not options:
        return None
    try:
        done = subprocess.run(["ssh", "-O", "check", *options[2:], _dest(config)],
                              capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    found = re.search(r"pid=(\d+)", done.stderr + done.stdout)
    return int(found.group(1)) if found else -1


def master_command(config):
    hours = hours_of(config)
    command = ["ssh", "-f", "-N", "-M", "-o", f"ControlPath={control_path(config)}",
               "-o", f"ControlPersist={hours * 3600}", "-o", "ServerAliveInterval=60", "-o", "ServerAliveCountMax=5",
               "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", "-o", "NumberOfPasswordPrompts=1",
               _dest(config)]
    return _in_scope(command)


def _in_scope(command):
    """Under systemd: the master in a transient scope of its own, so a restart of the server's unit
    (KillMode=control-group) does not end it (nor does it count as work an update would kill)."""
    try:
        from idtrackerai_validator_server.updater import systemd_unit
        unit = systemd_unit()
    except Exception:          # noqa: BLE001 — optional
        unit = None
    tool = shutil.which("systemd-run")
    if not unit or not tool:
        return command
    return [tool, "--user", "--scope", "--quiet", "--collect", f"--unit=idtrackerai-vsc-ssh-{int(time.time() * 1000)}", *command]


def _controlling_tty():
    import fcntl
    import termios
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


class Connection:
    """The one "Connect to VSC" being made (or the last one that ended)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = "idle"        # idle | connecting | connected | failed | cancelled
        self.proc = None
        self.fd = None
        self.raw = ""
        self.started = None
        self.ended = None
        self.error = None
        self.kind = None
        self.dest = None
        self.answered = 0          # output length when an answer was sent (the prompt is then gone)
        self.answers = 0

    # -- output --
    def _add(self, data):
        text = ANSI_RE.sub("", data.decode("utf-8", "replace")).replace("\r\n", "\n").replace("\r", "\n")
        with self.lock:
            self.raw = (self.raw + text)[-OUTPUT_MAX:]

    def output(self):
        lines = [line for line in self.raw.split("\n") if not SECRET_RE.search(line)]
        return "\n".join(lines).strip("\n")

    def links(self):
        out = []
        for link in LINK_RE.findall(self.output()):
            link = link.rstrip(".,;:!?)]}")
            if link not in out:
                out.append(link)
        return out

    def prompt(self):
        """The text ssh waits on (the last line, not ended), or None."""
        if self.state != "connecting" or self.proc is None or self.proc.poll() is not None:
            return None
        text = self.output()
        last = text.rsplit("\n", 1)[-1]
        if not last.strip() or len(self.raw) <= self.answered or self.raw.rstrip(" ").endswith("\n"):
            return None
        return last.strip()

    # -- lifecycle --
    def start(self, config):
        with self.lock:
            if self.state == "connecting" and self.proc and self.proc.poll() is None:
                return False
        try:
            command = master_command(config)
        except (Unavailable, OSError) as error:
            with self.lock:
                self.reset()
                self.state, self.kind, self.error = "failed", "unavailable", str(error)
                self.started = self.ended = time.time()
                self.dest = _dest(config)
            logger.warning("Connect to VSC unavailable: %s", error)
            return False
        pid = master_alive(config)
        if pid:
            self._connected(config, keep_until=True)
            return False
        import pty
        master, slave = pty.openpty()
        env = dict(os.environ, TERM="dumb", LC_ALL="C")
        env.pop("SSH_ASKPASS", None)
        try:
            proc = subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave, close_fds=True,
                                    start_new_session=True, preexec_fn=_controlling_tty, env=env)
        except OSError as error:
            os.close(master)
            os.close(slave)
            with self.lock:
                self.reset()
                self.state, self.kind, self.error = "failed", "other", f"Cannot run ssh: {error}"
                self.ended = time.time()
            return False
        os.close(slave)
        with self.lock:
            self.reset()
            self.state, self.proc, self.fd, self.started, self.dest = "connecting", proc, master, time.time(), _dest(config)
        threading.Thread(target=self._watch, args=(proc, master, config), daemon=True,
                         name="vsc-connect").start()
        return True

    def _watch(self, proc, fd, config):
        deadline = self.started + APPROVE_TIMEOUT_S
        timed_out = False
        while True:
            try:
                ready, _, _ = select.select([fd], [], [], 0.2)
            except (OSError, ValueError):
                ready = []
            if ready:
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    data = b""
                if data:
                    self._add(data)
            if proc.poll() is not None:
                while True:          # what is left (the backgrounded ssh keeps the terminal open)
                    try:
                        if not select.select([fd], [], [], 0.05)[0]:
                            break
                        data = os.read(fd, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    self._add(data)
                break
            if time.time() > deadline and not timed_out:
                timed_out = True
                _end(proc)
            if self.proc is not proc:          # cancelled
                _end(proc)
        try:
            os.close(fd)
        except OSError:
            pass
        with self.lock:
            if self.proc is not proc:
                return
            self.fd = None
            if self.state == "cancelled":
                return
        if proc.returncode == 0 and master_alive(config):
            self._connected(config)
            return
        from idtrackerai_validator_server.vsc_send import classify
        with self.lock:
            self.state, self.ended = "failed", time.time()
            if timed_out:
                self.kind = "timeout"
                self.error = (f"Not approved within {APPROVE_TIMEOUT_S // 60} min: press Connect to VSC again and "
                              "approve the link in the KU Leuven authenticator app")
            else:
                self.kind, self.error = classify(self.output())
                if self.kind == "auth":
                    self.error = ("The VSC refused the login: the two-factor approval was refused or expired, or this "
                                  "computer's key is not on your VSC account. Press Connect to VSC to try again.")
        logger.info("Connect to VSC (%s) failed: %s", self.dest, self.kind)

    def _connected(self, config, keep_until=False):
        now = time.time()
        saved = _read_state()
        if keep_until and saved.get("dest") == _dest(config):
            until = saved.get("until")
            connected_at = saved.get("connected_at")
        else:
            until, connected_at = now + hours_of(config) * 3600, now
            _write_state({"dest": _dest(config), "connected_at": connected_at, "until": until})
        with self.lock:
            self.state, self.ended, self.dest = "connected", now, _dest(config)
            self.error = self.kind = None
        if until:
            threading.Thread(target=_expire, args=(dict(config), until), daemon=True, name="vsc-expire").start()
        logger.info("Connected to the VSC (%s) until %s", _dest(config), time.ctime(until) if until else "?")

    def respond(self, text):
        with self.lock:
            if self.state != "connecting" or self.fd is None:
                raise ValueError("ssh is not waiting for an answer")
            self.answered = len(self.raw)
            self.answers += 1
            fd = self.fd
        os.write(fd, (str(text or "").replace("\n", "") + "\n").encode())

    def cancel(self):
        with self.lock:
            proc = self.proc
            if self.state != "connecting" or proc is None:
                return False
            self.state, self.ended, self.kind = "cancelled", time.time(), "cancelled"
            self.error = "Connect to VSC cancelled"
            self.proc = None
        _end(proc)
        return True


def _end(proc):
    """End ssh (its session: a systemd-run scope ends with it)."""
    if proc.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            continue


def _expire(config, until):
    while True:
        left = until - time.time()
        if left <= 0:
            break
        time.sleep(min(left, 600))
    saved = _read_state()
    if saved.get("dest") == _dest(config) and saved.get("until") == until:
        disconnect(config)


CONNECTION = Connection()
_alive_cache = {}


def disconnect(config):
    """End the connection (ssh -O exit) and a login being made."""
    CONNECTION.cancel()
    options = mux_options(config)
    try:
        if options:
            subprocess.run(["ssh", "-O", "exit", *options[2:], _dest(config)], capture_output=True,
                           timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    if _read_state().get("dest") == _dest(config):
        _clear_state()
    _alive_cache.clear()
    with CONNECTION.lock:
        if CONNECTION.state == "connected" or CONNECTION.dest == _dest(config):
            CONNECTION.reset()


def status(config, private=True):
    """For the page: state, connected_at / until, links and prompt of a login being made (`private`:
    only for whoever may change the settings), error / kind of the last failure."""
    conn = CONNECTION
    dest = _dest(config)
    out = {"state": "idle", "dest": dest, "hours": hours_of(config), "approve_timeout_s": APPROVE_TIMEOUT_S}
    if conn.dest == dest and conn.state in ("connecting", "failed", "cancelled"):
        out.update(state=conn.state, started=conn.started, ended=conn.ended, error=conn.error, kind=conn.kind,
                   deadline=(conn.started or 0) + APPROVE_TIMEOUT_S if conn.state == "connecting" else None)
        if private:
            out.update(links=conn.links(), prompt=conn.prompt(), answers=conn.answers,
                       output="\n".join(conn.output().split("\n")[-20:]))
            prompt = out["prompt"] or ""
            out["prompt_secret"] = bool(re.search(r"password|passphrase|passcode|code|pin\b|otp", prompt, re.I))
        if conn.state == "connecting":
            return out
    cached = _alive_cache.get(dest)
    if cached and time.time() - cached[0] < 2:
        pid = cached[1]
    else:
        pid = master_alive(config)
        _alive_cache[dest] = (time.time(), pid)
    if pid:
        saved = _read_state()
        if saved.get("dest") == dest:
            if saved.get("until") and saved["until"] < time.time():
                disconnect(config)
                return dict(out, state="idle")
            out.update(connected_at=saved.get("connected_at"), until=saved.get("until"))
        out.update(state="connected", error=None, kind=None)
        with conn.lock:
            if conn.dest == dest and conn.state != "connected":
                conn.state = "connected"
    elif conn.dest == dest and conn.state == "connected":
        with conn.lock:
            conn.reset()
    return out
