"""Data collector: send experiment folders from here to the VSC (KU Leuven HPC), into the VSC's
$FLYHOSTEL_VIDEOS with the same FlyHostelN/NX/<date>/ layout.

What the owner ran on the VSC before (a pull):
    rsync -arvzhR -e ssh cv3:/flyhostel_data/videos/./FlyHostel[23]/*X/2026-12-04_15-00-00/ $FLYHOSTEL_VIDEOS
Here it is a push from this computer, one rsync per experiment (a job, one item each, progress in
the console): `rsync -a --partial-dir=.rsync-partial <real folder>/ <vsc>:<videos>/<experiment>/`,
the folder made first on the VSC (`--rsync-path "mkdir -p … && rsync"`, any rsync version). The
result is what -R with /./ gave, without sending FlyHostelN (a link to another drive here) as a link.
Files already there with the same size and time are skipped (rsync's quick check); a transfer cut
off goes on where it stopped (the partial file waits in .rsync-partial/, so it never looks like a
finished chunk on the VSC). Only the experiment folders are written on the VSC; nothing else is
changed there or in ~/.ssh.

The VSC only lets this computer in after its owner signed in at the VSC firewall
(https://firewall.vscentrum.be/, KU Leuven authenticator, valid some hours), and then each login asks
for a two-factor approval (a link approved in the KU Leuven authenticator app): "Connect to VSC"
(vsc_connect.py) makes one login whose ssh connection every check and send reuse for hours
(`vsc_connect.mux_options`). Every send starts with a BatchMode ssh (no prompt, short timeout) over
it. When it cannot connect the send is refused with why and the command that pulls the same
experiments from the VSC instead (`pull_command`).

Settings (`settings()`): host (an ssh alias), user ("" = ~/.ssh/config's), videos (the VSC's
$FLYHOSTEL_VIDEOS; "" = asked over ssh at each check), pull_host (this computer's name on the VSC):
defaults in lab_paths, overridden by $VSC_CONFIG (saved from the Data collector tab). The last send
of each experiment is kept in $VSC_SENT_FILE.
"""
import json
import logging
import os
import re
import shlex
import subprocess
import threading
import time

from flask import jsonify, request

from idtrackerai_validator_server import lab_paths, vsc_connect
from idtrackerai_validator_server.jobs import start_job
from idtrackerai_validator_server.processes import RsyncStopped, run_rsync

logger = logging.getLogger(__name__)

CONFIG_FILE = lab_paths.VSC_CONFIG
SENT_FILE = lab_paths.VSC_SENT_FILE
FIREWALL_URL = lab_paths.VSC_FIREWALL_URL
DEFAULTS = {"host": lab_paths.VSC_HOST, "user": lab_paths.VSC_USER, "videos": lab_paths.VSC_VIDEOS,
            "pull_host": lab_paths.VSC_PULL_HOST, "persist_hours": str(lab_paths.VSC_PERSIST_HOURS)}
CONNECT_TIMEOUT_S = 8          # ssh ConnectTimeout of the check
CHECK_TIMEOUT_S = 25           # the whole check (login + a few echo)
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
               "-o", "ServerAliveCountMax=4"]
EXPERIMENT_RE = re.compile(r"^FlyHostel\d+/\d+X/\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
USER_RE = re.compile(r"^([A-Za-z0-9._-]*)$")
PATH_RE = re.compile(r"^/[A-Za-z0-9._+/-]*$")      # what goes into a remote shell command unquoted-safe
FIREWALL_TEXT = ("cv3 is not unlocked at the VSC firewall: open {url}, sign in with your KU Leuven "
                 "authenticator, then press Send again")

_lock = threading.Lock()          # one send at a time
_sending = set()
_stop = threading.Event()         # Stop pressed: no further experiment starts, the running rsync ends
_last_check = {}
_file_lock = threading.Lock()


# ---- settings ------------------------------------------------------------------------------------

def _read_json(path):
    try:
        with open(path) as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
    os.replace(tmp, path)


def settings():
    saved = _read_json(CONFIG_FILE)
    return {key: str(saved.get(key, default) or "").strip() if key in saved else default
            for key, default in DEFAULTS.items()}


def clean_settings(values):
    """The settings given, checked (ValueError): they end up in ssh / rsync command lines."""
    out = settings()
    for key in DEFAULTS:
        if key in values:
            out[key] = str(values[key] or "").strip()
    if not HOST_RE.match(out["host"]):
        raise ValueError(f"Not a host name or ssh alias: {out['host']!r}")
    if not USER_RE.match(out["user"]):
        raise ValueError(f"Not a user name: {out['user']!r}")
    out["videos"] = out["videos"].rstrip("/") if out["videos"] != "/" else out["videos"]
    if out["videos"] and (not PATH_RE.match(out["videos"]) or out["videos"] == "/" or "/../" in out["videos"] + "/"):
        raise ValueError(f"The VSC folder must be an absolute path (letters, digits, . _ + - /): {out['videos']!r}")
    if not HOST_RE.match(out["pull_host"]):
        raise ValueError(f"Not a host name or ssh alias: {out['pull_host']!r}")
    if not re.match(r"^\d{1,2}$", out["persist_hours"]) or not 1 <= int(out["persist_hours"]) <= vsc_connect.MAX_HOURS:
        raise ValueError(f"Hours connected: a whole number from 1 to {vsc_connect.MAX_HOURS}: {out['persist_hours']!r}")
    return out


def save_settings(values):
    before = settings()
    out = clean_settings(values)
    if destination(before) != destination(out):
        vsc_connect.disconnect(before)         # a connection to the old destination is no use
    _write_json(CONFIG_FILE, out)
    _last_check.clear()
    return out


def destination(config):
    return f"{config['user']}@{config['host']}" if config["user"] else config["host"]


# ---- connection check ------------------------------------------------------------------------------

def classify(stderr):
    """(kind, message) of a failed ssh: firewall (no connection: the VSC firewall drops it), auth,
    hostkey, dns, other."""
    text = (stderr or "").strip()
    low = text.lower()
    if any(s in low for s in ("timed out", "no route to host", "network is unreachable", "connection refused",
                              "connection closed by", "connection reset", "kex_exchange_identification")):
        return "firewall", FIREWALL_TEXT.format(url=FIREWALL_URL)
    if "could not resolve hostname" in low:
        return "dns", f"The VSC host name cannot be found ({text.splitlines()[-1]}): check the host in the settings"
    if "host key verification failed" in low or "remote host identification has changed" in low:
        return "hostkey", ("ssh does not know the VSC's host key (or it changed): connect to the VSC once by hand "
                           "from a terminal on this computer and check the key it shows")
    if "permission denied" in low or "too many authentication failures" in low:
        return "auth", ("The VSC asks for its two-factor approval: press Connect to VSC, open the link it shows and "
                        "approve it in the KU Leuven authenticator app, then Send again (one approval lasts hours)")
    last = text.splitlines()[-1] if text else "no message"
    return "other", f"ssh to the VSC failed: {last}"


def check(config=None, timeout=CHECK_TIMEOUT_S):
    """Can this computer reach the VSC now? {ok, kind, error, videos (the folder sends go to),
    videos_env (the VSC's $FLYHOSTEL_VIDEOS), videos_exists, rsync, at}."""
    config = config or settings()
    configured = config["videos"]
    script = (
        'echo "@@FHV=$FLYHOSTEL_VIDEOS"\n'
        'if [ -z "$FLYHOSTEL_VIDEOS" ]; then bash -lc \'echo "@@FHVL=$FLYHOSTEL_VIDEOS"\' 2>/dev/null </dev/null; fi\n'
        'command -v rsync >/dev/null 2>&1 && echo "@@RSYNC=$(rsync --version | head -1)"\n'
        'echo "@@HOST=$(hostname)"\n'
    )
    if configured:
        script += f'[ -d {shlex.quote(configured)} ] && echo "@@DIR=1"\n'
    result = {"ok": False, "kind": None, "error": None, "videos": None, "videos_env": None,
              "videos_exists": None, "rsync": None, "vsc_host": None, "at": time.time(),
              "destination": destination(config)}
    command = ["ssh", *SSH_OPTIONS[:2], "-o", f"ConnectTimeout={CONNECT_TIMEOUT_S}", *vsc_connect.mux_options(config),
               destination(config), "bash -s"]
    try:
        done = subprocess.run(command, input=script, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        result["kind"], result["error"] = "firewall", FIREWALL_TEXT.format(url=FIREWALL_URL)
        return _keep(config, result)
    except OSError as error:
        result["kind"], result["error"] = "other", f"Cannot run ssh: {error}"
        return _keep(config, result)
    if done.returncode != 0 and "@@HOST=" not in done.stdout:
        result["kind"], result["error"] = classify(done.stderr)
        result["detail"] = _redact(done.stderr)
        return _keep(config, result)
    env = None
    for line in done.stdout.splitlines():
        if line.startswith("@@FHV=") and line[6:].strip():
            env = line[6:].strip()
        elif line.startswith("@@FHVL=") and line[7:].strip() and not env:
            env = line[7:].strip()
        elif line.startswith("@@RSYNC="):
            result["rsync"] = line[8:].strip()
        elif line.startswith("@@HOST="):
            result["vsc_host"] = line[7:].strip()
        elif line == "@@DIR=1":
            result["videos_exists"] = True
    result["videos_env"] = env
    result["ok"] = True
    if configured:
        result["videos"] = configured
        result["videos_exists"] = bool(result["videos_exists"])
    elif env and PATH_RE.match(env.rstrip("/")) and env.rstrip("/"):
        result["videos"] = env.rstrip("/")
        result["videos_exists"] = True            # bash -lc / echo only: checked by the send's mkdir
    if not result["rsync"]:
        result["ok"], result["kind"], result["error"] = False, "rsync", "The VSC has no rsync on its PATH"
    elif not result["videos"]:
        result["ok"], result["kind"] = False, "videos"
        result["error"] = ("The VSC's $FLYHOSTEL_VIDEOS is not set in its non-interactive shell: write the folder "
                           "in the settings (VSC folder)")
    elif not result["videos_exists"]:
        result["ok"], result["kind"] = False, "videos"
        result["error"] = f"{result['videos']} does not exist on the VSC: check the VSC folder in the settings"
    return _keep(config, result)


def _redact(text):
    """ssh's stderr without anything that looks like a key or certificate."""
    lines = [line for line in (text or "").splitlines()
             if not re.search(r"(BEGIN|END) .*(KEY|CERTIFICATE)|ssh-(rsa|ed25519)\s+AAAA|AAAA[0-9A-Za-z+/]{40,}", line)]
    return "\n".join(lines[-8:])


def _keep(config, result):
    _last_check.clear()
    _last_check[json.dumps(config, sort_keys=True)] = result
    return result


def last_check(config):
    return _last_check.get(json.dumps(config, sort_keys=True))


# ---- what to send / the pull command ---------------------------------------------------------------

def check_experiments(experiments, root):
    out = []
    for experiment in experiments or []:
        experiment = str(experiment or "").strip().strip("/")
        if not EXPERIMENT_RE.match(experiment):
            raise ValueError(f"Not an experiment folder (FlyHostelN/NX/YYYY-MM-DD_HH-MM-SS): {experiment!r}")
        if not os.path.isdir(os.path.join(root, experiment)):
            raise ValueError(f"{experiment} is not here")
        if experiment not in out:
            out.append(experiment)
    if not out:
        raise ValueError("No experiment given")
    return out


def pull_command(experiments, root, config=None):
    """The command to run on the VSC pulling `experiments` from here (the owner's, one source per
    experiment): what to do when the VSC firewall blocks this computer."""
    config = config or settings()
    sources = " ".join(f"{config['pull_host']}:{root.rstrip('/')}/./{e}/" for e in experiments)
    target = shlex.quote(config["videos"]) + "/" if config["videos"] else '"$FLYHOSTEL_VIDEOS"/'
    return f"rsync -avhR --partial-dir=.rsync-partial -e ssh {sources} {target}"


def push_arguments(experiment, root, config, videos):
    """rsync arguments sending one experiment folder."""
    source = os.path.realpath(os.path.join(root, experiment))
    remote = f"{videos}/{experiment}"
    return ["-a", "--partial-dir=.rsync-partial", "-e", " ".join(["ssh", *SSH_OPTIONS, *vsc_connect.mux_options(config)]),
            f"--rsync-path=mkdir -p {shlex.quote(remote)} && rsync",
            f"{source}/", f"{destination(config)}:{remote}/"]


def sent():
    return _read_json(SENT_FILE)


def _note_sent(experiment, record):
    with _file_lock:
        data = sent()
        data[experiment] = record
        _write_json(SENT_FILE, data)


class SendRefused(Exception):
    def __init__(self, message, status, **fields):
        super().__init__(message)
        self.status, self.fields = status, fields


def start_send(experiments, root, busy=lambda: set()):
    """Check the connection, then a job sending `experiments` (one item each). SendRefused: 409 a
    send runs / cannot connect (with `kind`, `command`), 400 bad experiments or settings."""
    config = settings()
    experiments = check_experiments(experiments, root)
    fetching = sorted(set(experiments) & set(busy()))
    if fetching:
        raise SendRefused(f"Still being fetched from cv2: {', '.join(fetching)}", 409)
    if not _lock.acquire(blocking=False):
        raise SendRefused("A send to the VSC is already running", 409)
    try:
        result = check(config)
        if not result["ok"]:
            raise SendRefused(result["error"], 409 if result["kind"] in ("firewall", "auth", "hostkey") else 400,
                              kind=result["kind"], command=pull_command(experiments, root, config),
                              firewall_url=FIREWALL_URL, check=result)
        videos = result["videos"]
    except BaseException:
        _lock.release()
        raise
    _stop.clear()
    _sending.update(experiments)

    def work(job):
        failed, stopped = [], []
        try:
            for index, experiment in enumerate(experiments):
                if _stop.is_set():
                    job.update(index, status="stopped", error="stopped before it started")
                    _note_sent(experiment, {"status": "stopped", "at": time.time(), "error": "stopped before it started",
                                            "to": f"{destination(config)}:{videos}/{experiment}"})
                    stopped.append(experiment)
                    _sending.discard(experiment)
                    continue
                job.update(index, status="running")
                started = time.time()
                try:
                    run_rsync(push_arguments(experiment, root, config, videos),
                              lambda p, i=index: job.update(i, progress=p), stop=_stop)
                    job.update(index, status="done", progress=1.0)
                    _note_sent(experiment, {"status": "done", "at": time.time(), "seconds": round(time.time() - started),
                                            "to": f"{destination(config)}:{videos}/{experiment}"})
                except RsyncStopped as error:
                    job.update(index, status="stopped", error=str(error))
                    _note_sent(experiment, {"status": "stopped", "at": time.time(), "error": str(error)[:500],
                                            "to": f"{destination(config)}:{videos}/{experiment}"})
                    stopped.append(experiment)
                except Exception as error:
                    logger.exception("Sending %s to the VSC failed", experiment)
                    message = str(error)
                    if "ssh" in message.lower() or "connection" in message.lower():
                        kind, text = classify(message)
                        if kind == "firewall":
                            message = f"{text} ({message})"
                    job.update(index, status="failed", error=message)
                    _note_sent(experiment, {"status": "failed", "at": time.time(), "error": message[:500],
                                            "to": f"{destination(config)}:{videos}/{experiment}"})
                    failed.append(experiment)
                finally:
                    _sending.discard(experiment)
            job.result = {"experiments": experiments, "failed": failed, "stopped": stopped, "videos": videos,
                          "command": pull_command(failed, root, config) if failed else None}
            if failed:
                raise RuntimeError(f"{len(failed)} experiment(s) not sent: {', '.join(failed)}")
        finally:
            _sending.difference_update(experiments)
            _stop.clear()
            _lock.release()

    return start_job(f"Send {len(experiments)} experiment(s) to the VSC ({destination(config)}:{videos})",
                     experiments, work)


def stop_send():
    """Stop the running send: no further experiment starts, the running rsync (and its ssh) ends with
    SIGTERM, its partial file kept in .rsync-partial/ on the VSC. The Connect to VSC connection stays.
    False when no send runs."""
    if not _lock.locked():
        return False
    _stop.set()
    return True


def stopping():
    return _stop.is_set() and _lock.locked()


# ---- routes ------------------------------------------------------------------------------------------

def register_vsc_send(app, busy=lambda: set()):
    """/api/collector/vsc*: the Data collector's "Send to VSC". `busy()` = experiments being fetched."""
    from idtrackerai_validator_server.pipeline_csv import may_edit

    root = os.environ["FLYHOSTEL_VIDEOS"]

    def state():
        config = settings()
        allowed, why = may_edit()
        return {"settings": config, "defaults": DEFAULTS, "destination": destination(config),
                "connection": vsc_connect.status(config, private=allowed),
                "check": last_check(config), "firewall_url": FIREWALL_URL, "sent": sent(),
                "sending": sorted(_sending), "stopping": stopping(), "root": root, "can_edit": allowed, "permission": why}

    @app.route("/api/collector/vsc", methods=["GET"])
    def vsc_state():
        return jsonify(state())

    @app.route("/api/collector/vsc/settings", methods=["POST"])
    def vsc_settings():
        allowed, why = may_edit()
        if not allowed:
            return jsonify({"error": f"Not allowed to change the VSC settings: {why}"}), 403
        try:
            save_settings(request.get_json(silent=True) or {})
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify(state())

    def refused():
        allowed, why = may_edit()
        return None if allowed else (jsonify({"error": f"Not allowed to connect to the VSC from here: {why}"}), 403)

    @app.route("/api/collector/vsc/connect", methods=["POST"])
    def vsc_connect_start():
        if refused():
            return refused()
        vsc_connect.CONNECTION.start(settings())
        return jsonify(state())

    @app.route("/api/collector/vsc/connect/respond", methods=["POST"])
    def vsc_connect_respond():
        if refused():
            return refused()
        body = request.get_json(silent=True) or {}
        try:
            vsc_connect.CONNECTION.respond(body.get("text", ""))
        except (ValueError, OSError) as error:
            return jsonify({"error": str(error)}), 409
        time.sleep(0.3)                          # ssh's next line, if any
        return jsonify(state())

    @app.route("/api/collector/vsc/connect/cancel", methods=["POST"])
    def vsc_connect_cancel():
        if refused():
            return refused()
        vsc_connect.CONNECTION.cancel()
        return jsonify(state())

    @app.route("/api/collector/vsc/disconnect", methods=["POST"])
    def vsc_disconnect():
        if refused():
            return refused()
        vsc_connect.disconnect(settings())
        return jsonify(state())

    @app.route("/api/collector/vsc/check", methods=["POST"])
    def vsc_check():
        check(settings())
        return jsonify(state())

    @app.route("/api/collector/vsc/command", methods=["POST"])
    def vsc_command():
        body = request.get_json(silent=True) or {}
        try:
            experiments = check_experiments(body.get("experiments"), root)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify({"command": pull_command(experiments, root), "experiments": experiments})

    @app.route("/api/collector/vsc/send", methods=["POST"])
    def vsc_send():
        body = request.get_json(silent=True) or {}
        try:
            job = start_send(body.get("experiments"), root, busy)
        except SendRefused as error:
            return jsonify({"error": str(error), **error.fields}), error.status
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        return jsonify(job.to_dict()), 202

    @app.route("/api/collector/vsc/send/stop", methods=["POST"])
    def vsc_send_stop():
        if not stop_send():
            return jsonify({"error": "No send to the VSC is running", **state()}), 409
        return jsonify(state())
