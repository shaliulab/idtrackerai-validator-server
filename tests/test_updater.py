"""updater.py: version comparison, release pages, install detection, the refused updates.

    python -m unittest tests.test_updater
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import updater


def sh(cwd, *args):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def make_repo(path, branch="master"):
    os.makedirs(path, exist_ok=True)
    sh(path, "git", "init", "-q", "-b", branch)
    sh(path, "git", "config", "user.email", "t@example.org")
    sh(path, "git", "config", "user.name", "t")
    return commit(path, "a.txt", "1")


def commit(path, name, text):
    with open(os.path.join(path, name), "w") as f:
        f.write(text)
    sh(path, "git", "add", name)
    sh(path, "git", "commit", "-q", "-m", text)
    return sh(path, "git", "rev-parse", "HEAD")


class Versions(unittest.TestCase):
    def test_order(self):
        c = updater.compare_versions
        self.assertEqual(c("v1.5.0", "1.5.0"), 0)
        self.assertEqual(c("1.5", "1.5.0"), 0)
        self.assertEqual(c("1.10.0", "1.9.9"), 1)
        self.assertEqual(c("1.4.1", "1.5.0"), -1)
        self.assertEqual(c("2.0.0", "1.99.99"), 1)
        self.assertEqual(c("1.6.0rc1", "1.6.0"), -1)      # a pre-release before its release
        self.assertEqual(c("1.6.0-beta.2", "1.5.9"), 1)
        self.assertEqual(c("1.5.0+local", "1.5.0"), 0)    # build metadata
        with self.assertRaises(ValueError):
            updater.parse_version("latest")

    def test_summary(self):
        notes = "\n".join("line {}".format(i) for i in range(500))
        short = updater.summarize(notes, limit=100)
        self.assertLessEqual(len(short), 102)
        self.assertTrue(short.endswith("…"))
        self.assertEqual(updater.summarize("short"), "short")

    def test_html_to_text(self):
        text = updater.html_to_text("<h2>What&#39;s new</h2><ul><li><p><strong>A</strong> b</p></li><li>c</li></ul>")
        self.assertIn("## What's new", text)
        self.assertIn("- A b", text)
        self.assertIn("- c", text)


class Requirements(unittest.TestCase):
    def test_filter(self):
        reqs = ["flask>=2.2.5", "numpy>=1.21.6,<2", "flyhostel[idtrackerai] @ https://github.com/x/flyhostel/archive/a.tar.gz",
                "imgstore-shaliulab @ file:///home/x/imgstore", "sleap-io==0.9.5; extra == \"sleap\"",
                "tomli; python_version < '3.0'", "scipy", "newpackage>=1", "idtrackerai-shaliulab>=4"]
        installed = {"flask": "3.0.0", "numpy": "2.1.0", "scipy": "1.11"}
        self.assertEqual(updater.filter_requirements(reqs, installed), ["numpy<2,>=1.21.6", "newpackage>=1"])


class Pins(unittest.TestCase):
    def test_read_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_repo(tmp)
            commit(tmp, "setup.py", 'PINS = {\n    "idtrackerai-validator-client": "' + "a" * 40 + '",\n'
                   '    "flyhostel": "' + "b" * 40 + '",\n    "flyhostel/libraries/imgstore": "' + "c" * 40 + '",\n}\n'
                   "setup(version='1.6.0')\n")
            pins = updater.read_pins(tmp, "HEAD")
            self.assertEqual(pins["flyhostel"], "b" * 40)
            self.assertEqual(pins["flyhostel/libraries/imgstore"], "c" * 40)
            self.assertEqual(updater.source_version_at(tmp, "HEAD"), "1.6.0")
            self.assertEqual(updater.dep_pin("imgstore-shaliulab", pins, {}), "c" * 40)


class Checkout(unittest.TestCase):
    def test_blockers(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_repo(tmp)
            self.assertEqual(updater.git_blockers(tmp), [])
            with open(os.path.join(tmp, "untracked.txt"), "w") as f:
                f.write("x")
            self.assertEqual(updater.git_blockers(tmp), [], "untracked files do not block")
            with open(os.path.join(tmp, "a.txt"), "w") as f:
                f.write("changed")
            blockers = updater.git_blockers(tmp)
            self.assertEqual(len(blockers), 1)
            self.assertIn("uncommitted changes (a.txt)", blockers[0])
            sh(tmp, "git", "checkout", "-q", "a.txt")
            sh(tmp, "git", "checkout", "-q", "-b", "feature")
            self.assertIn("on branch feature", updater.git_blockers(tmp)[0])
            sh(tmp, "git", "checkout", "-q", "--detach")
            self.assertIn("detached", updater.git_blockers(tmp)[0])

    def test_plan_dep(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = make_repo(tmp)
            second = commit(tmp, "a.txt", "2")
            third = commit(tmp, "a.txt", "3")
            dep = {"name": "flyhostel", "editable": True, "path": tmp}
            plan = updater.plan_dep
            self.assertEqual(plan(dep, second)["action"], "keep")            # ahead of the pin
            self.assertEqual(plan(dep, third)["action"], "keep")             # at it
            self.assertEqual(plan(dep, None)["action"], "keep")              # no pin
            self.assertEqual(plan(dict(dep, editable=False), third)["action"], "keep")
            sh(tmp, "git", "reset", "-q", "--hard", first)
            self.assertEqual(plan(dep, third)["action"], "ff")               # behind, clean
            with open(os.path.join(tmp, "a.txt"), "w") as f:
                f.write("dirty")
            self.assertEqual(plan(dep, third)["action"], "refuse")           # behind, dirty
            sh(tmp, "git", "checkout", "-q", "a.txt")
            commit(tmp, "b.txt", "diverged")
            out = plan(dep, third)
            self.assertEqual(out["action"], "refuse")                        # diverged
            self.assertIn("neither contains nor is behind", out["reason"])
            self.assertEqual(plan(dep, "f" * 40)["action"], "refuse")        # unknown commit


class Install(unittest.TestCase):
    def test_kinds(self):
        root = updater.package_root()
        dist = mock.Mock()
        dist.read_text.return_value = json.dumps({"url": "file://" + root, "dir_info": {"editable": True}})
        with mock.patch.object(updater.importlib.metadata, "distribution", return_value=dist), \
                mock.patch.object(updater.os.path, "exists", side_effect=lambda p: False if p == "/.dockerenv" else os.path.lexists(p)), \
                mock.patch.object(updater, "_git_ok", return_value=True), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VALIDATOR_INSTALL", None)
            self.assertEqual(updater.detect_install()["kind"], "git")
            dist.read_text.return_value = json.dumps({"url": "file:///somewhere/else", "dir_info": {}})
            self.assertEqual(updater.detect_install()["kind"], "pip")
            dist.read_text.return_value = json.dumps({"url": "file://" + root, "dir_info": {"editable": True}})
            with mock.patch.object(updater, "_git_ok", return_value=False):
                self.assertEqual(updater.detect_install()["kind"], "pip")    # editable, no git checkout
        with mock.patch.object(updater.os.path, "exists", side_effect=lambda p: p == "/.dockerenv" or os.path.lexists(p)):
            os.environ.pop("VALIDATOR_INSTALL", None)
            self.assertEqual(updater.detect_install()["kind"], "docker")
        with mock.patch.dict(os.environ, {"VALIDATOR_INSTALL": "windows"}):
            self.assertEqual(updater.detect_install()["kind"], "windows")

    def test_systemd_unit(self):
        cgroup = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/idtrackerai-viewer.service\n"
        with mock.patch.dict(os.environ, {"INVOCATION_ID": "x"}), \
                mock.patch("builtins.open", mock.mock_open(read_data=cgroup)):
            self.assertEqual(updater.systemd_unit(), {"unit": "idtrackerai-viewer.service", "user": True})
        with mock.patch.dict(os.environ, {"INVOCATION_ID": "x"}), \
                mock.patch("builtins.open", mock.mock_open(read_data="0::/system.slice/viewer.service\n")):
            self.assertEqual(updater.systemd_unit(), {"unit": "viewer.service", "user": False})
        env = dict(os.environ)
        env.pop("INVOCATION_ID", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(updater.systemd_unit())


RELEASE = {"tag": "v9.0.0", "version": "9.0.0", "name": "v9.0.0", "notes": "## New\n- things", "url": "https://x/v9.0.0",
           "published_at": None, "assets": [], "source": "api"}


class Endpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        make_repo(self.root)
        self.app = Flask(__name__)
        self.app.config["SECRET_KEY"] = "test"
        updater.register_updater(self.app, get_commit=lambda: {"commit": "abc1234", "date": None, "dirty": False},
                                 get_version=lambda: "1.5.0")
        install = {"kind": "git", "root": self.root, "python": "python", "reason": "test", "service": None}
        self.patches = [mock.patch.object(updater, "latest_release", return_value=RELEASE),
                        mock.patch.object(updater, "detect_install", return_value=install),
                        mock.patch.object(updater, "start_helper"),
                        mock.patch.object(updater, "STATUS_FILE", os.path.join(self.root, "status.json")),
                        mock.patch("idtrackerai_validator_server.jobs.running_jobs", return_value=[]),
                        mock.patch.object(updater, "cgroup_processes", return_value=[]),
                        mock.patch.object(updater, "other_work", return_value=[])]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)     # also when setUp fails below: a patch left running broke later tests
        self.client = self.app.test_client()

    def remote(self):
        return {"REMOTE_ADDR": "10.1.2.3"}

    def test_check(self):
        data = self.client.get("/api/update/check").get_json()
        self.assertEqual(data["state"], "update_available")
        self.assertTrue(data["can_apply"])
        self.assertTrue(data["admin"])
        self.assertEqual(self.client.get("/api/update/check", environ_base=self.remote()).get_json()["admin"], False)
        health = self.client.get("/api/health").get_json()
        self.assertEqual((health["version"], health["commit"]), ("1.5.0", "abc1234"))

    def test_not_admin(self):
        response = self.client.post("/api/update/apply", json={}, environ_base=self.remote())
        self.assertEqual(response.status_code, 403)
        self.assertIn("ask your admin", response.get_json()["error"])
        updater.start_helper.assert_not_called()

    def test_loopback_only(self):
        # no password path: a remote browser can never apply, whatever the environment says
        with mock.patch.dict(os.environ, {"VALIDATOR_ADMIN_PASSWORD": "s3cret"}):
            self.assertEqual(self.client.post("/api/update/admin", json={"password": "s3cret"},
                                              environ_base=self.remote()).status_code, 404)
            self.assertEqual(self.client.post("/api/update/apply", json={}, environ_base=self.remote()).status_code, 403)
            self.assertNotIn("admin_password", self.client.get("/api/update/check").get_json())
        self.assertEqual(self.client.post("/api/update/apply", json={}, environ_base={"REMOTE_ADDR": "::1"}).status_code, 202)
        with mock.patch.dict(os.environ, {"VALIDATOR_ADMIN_LOCALHOST": "0"}):
            self.assertEqual(self.client.post("/api/update/apply", json={}).status_code, 403)

    def test_cgroup_process_blocks(self):
        proc = {"pid": 4242, "name": "preprocess-sample", "command": "/env/bin/python3.7 /env/bin/preprocess-sample --store-path x"}
        with mock.patch.object(updater, "cgroup_processes", return_value=[proc]):
            check = self.client.get("/api/update/check").get_json()
            self.assertEqual(check["busy"]["jobs"][0]["title"], "preprocess-sample (pid 4242)")
            response = self.client.post("/api/update/apply", json={})
            self.assertEqual(response.status_code, 409)
            self.assertIn("preprocess-sample (pid 4242)", response.get_json()["error"])
            updater.start_helper.assert_not_called()
            self.assertEqual(self.client.post("/api/update/apply", json={"force": True}).status_code, 202)

    def test_dirty(self):
        with open(os.path.join(self.root, "a.txt"), "w") as f:
            f.write("changed")
        self.assertFalse(self.client.get("/api/update/check").get_json()["can_apply"])
        response = self.client.post("/api/update/apply", json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn("uncommitted changes", response.get_json()["error"])
        updater.start_helper.assert_not_called()

    def test_jobs_running(self):
        with mock.patch("idtrackerai_validator_server.jobs.running_jobs",
                        return_value=[{"id": "3", "title": "Pre-download FlyHostel1_16X"}]):
            response = self.client.post("/api/update/apply", json={})
            self.assertEqual(response.status_code, 409)
            self.assertIn("Pre-download FlyHostel1_16X", response.get_json()["error"])
            updater.start_helper.assert_not_called()
            self.assertEqual(self.client.post("/api/update/apply", json={"force": True}).status_code, 202)
            updater.start_helper.assert_called_once()

    def test_stale_version_and_up_to_date(self):
        self.assertEqual(self.client.post("/api/update/apply", json={"version": "8.0.0"}).status_code, 409)
        with mock.patch.object(updater, "latest_release", return_value=dict(RELEASE, tag="v1.5.0", version="1.5.0")):
            self.client.get("/api/update/check")
            self.assertEqual(self.client.post("/api/update/apply", json={}).status_code, 400)

    def test_pip_install(self):
        install = {"kind": "pip", "root": os.path.join(self.root, "pkg"), "python": "/env/bin/python", "reason": "pip",
                   "service": None}
        os.makedirs(install["root"])
        with mock.patch.object(updater, "detect_install", return_value=install):
            data = self.client.get("/api/update/check").get_json()
            self.assertTrue(data["can_apply"], data["blockers"])
            self.assertEqual(len(data["commands"]), 1)
            self.assertIn("pip install --upgrade", data["commands"][0])
            self.assertIn("v9.0.0", data["commands"][0])
            self.assertNotIn("restart", data["commands"][0])
            self.assertIn("Then restart the server.", data["notes"])
            # remote: refused
            self.assertEqual(self.client.post("/api/update/apply", json={}, environ_base=self.remote()).status_code, 403)
            with mock.patch("idtrackerai_validator_server.jobs.running_jobs",
                            return_value=[{"id": "4", "title": "Fetch FlyHostel1 2026-12-01"}]):
                response = self.client.post("/api/update/apply", json={})
                self.assertEqual(response.status_code, 409)
                self.assertIn("Fetch FlyHostel1", response.get_json()["error"])
            with mock.patch.object(updater, "other_work", return_value=[{"id": "pid-7", "title": "preprocess_sample of X (pid 7)"}]):
                self.assertEqual(self.client.post("/api/update/apply", json={}).status_code, 409)
            updater.start_helper.assert_not_called()
            response = self.client.post("/api/update/apply", json={})
            self.assertEqual(response.status_code, 202, response.get_json())
            plan = updater.start_helper.call_args[0][0]
            self.assertEqual(plan["kind"], "pip")
            self.assertEqual(plan["to"]["tag"], "v9.0.0")

    def test_pip_install_not_writable(self):
        install = {"kind": "pip", "root": "/proc/1/nonexistent/pkg", "python": "/env/bin/python", "reason": "pip",
                   "service": None}
        with mock.patch.object(updater, "detect_install", return_value=install):
            data = self.client.get("/api/update/check").get_json()
            self.assertFalse(data["can_apply"])
            self.assertIn("No write access", " ".join(data["blockers"]))
            self.assertEqual(self.client.post("/api/update/apply", json={}).status_code, 409)
            updater.start_helper.assert_not_called()

    def test_docker_not_applied(self):
        install = {"kind": "docker", "root": "/app", "python": "/venv/bin/python", "reason": "docker", "service": None}
        with mock.patch.object(updater, "detect_install", return_value=install):
            self.assertFalse(self.client.get("/api/update/check").get_json()["can_apply"])
            self.assertEqual(self.client.post("/api/update/apply", json={}).status_code, 400)

    def test_offline(self):
        with mock.patch.object(updater, "latest_release", side_effect=updater.UpdateError("Could not reach GitHub")):
            response = self.client.get("/api/update/check")
            self.assertEqual(response.status_code, 502)
            self.assertIn("Could not reach GitHub", response.get_json()["error"])


class CommandText(unittest.TestCase):
    """Every entry of `commands` is a command line to paste as is: no advice in it (item: "then restart the
    server" was shown as a command)."""

    RELEASE = {"tag": "v9.0.0", "url": "https://x/v9.0.0"}

    def kinds(self):
        user = {"unit": "idtrackerai-viewer.service", "user": True}
        return [{"kind": "pip", "python": "/env/bin/python", "root": "/env/lib/site-packages/idtrackerai_validator_server"},
                {"kind": "pip", "python": "/my env/bin/python", "root": "/r", "service": user, "no_user_site": True},
                {"kind": "git", "python": "/env/bin/python", "root": "/home/u/opt/server", "service": user},
                {"kind": "git", "python": "/env/bin/python", "root": "/srv/server"},
                {"kind": "windows", "python": "C:/x/python.exe", "root": "C:/x"},
                {"kind": "docker", "python": "/venv/bin/python", "root": "/app"}]

    def test_no_prose_in_commands(self):
        import shlex
        for install in self.kinds():
            for line in updater.commands(install, self.RELEASE):
                self.assertNotIn("then", line.lower(), (install, line))
                self.assertNotIn("#", line, (install, line))
                shlex.split(line)      # valid shell quoting
            self.assertTrue(updater.commands(install, self.RELEASE) or updater.command_notes(install, self.RELEASE))

    def test_pip_command_is_what_the_button_runs(self):
        import shlex
        install = {"kind": "pip", "python": "/my env/bin/python", "root": "/r", "no_user_site": True}
        line, = updater.commands(install, self.RELEASE)
        args = updater.pip_install_args(install, "v9.0.0")
        self.assertEqual(shlex.split(line), args)
        self.assertEqual(args[:5], ["/my env/bin/python", "-s", "-m", "pip", "install"])
        self.assertEqual(args[-1], "idtrackerai_validator_server @ {}/{}/archive/refs/tags/v9.0.0.tar.gz".format(
            updater.lab_paths.UPDATE_WEB, updater.lab_paths.UPDATE_REPO))
        self.assertNotIn("-s", updater.pip_install_args(dict(install, no_user_site=False), "v9.0.0"))

    def test_notes(self):
        notes = updater.command_notes({"kind": "pip", "service": None}, self.RELEASE)
        self.assertIn("Then restart the server.", notes)
        notes = updater.command_notes({"kind": "pip", "service": {"unit": "v.service", "user": True}}, self.RELEASE)
        self.assertIn("Then restart the server: systemctl --user restart v.service", notes)
        git = updater.commands({"kind": "git", "python": "/p", "root": "/r",
                                "service": {"unit": "v.service", "user": True}}, self.RELEASE)
        self.assertEqual(git[-1], "systemctl --user restart v.service")
        self.assertEqual(updater.commands({"kind": "windows", "python": "p", "root": "r"}, self.RELEASE), [])
        self.assertIn("https://x/v9.0.0", updater.command_notes({"kind": "windows"}, self.RELEASE)[0])


class PipFailure(unittest.TestCase):
    def test_reason(self):
        lines = ["  error: subprocess-exited-with-error",
                 "      Building the web interface needs Node.js >= 18.0 (found v12.22 at /usr/bin/node). Install ...",
                 "  ERROR: Failed building wheel for idtrackerai_validator_server",
                 "ERROR: Failed to build installable wheels for some pyproject.toml based projects"]
        self.assertEqual(updater.pip_failure(lines),
                         "Building the web interface needs Node.js >= 18.0 (found v12.22 at /usr/bin/node). Install ...")
        self.assertEqual(updater.pip_failure(["a", "b", "ERROR: Failed to build x"]), "a / b / ERROR: Failed to build x")


class OtherWork(unittest.TestCase):
    def test_encoder_and_tools(self):
        encoder = mock.Mock()
        encoder.lock = __import__("threading").Lock()
        encoder.state = {("f", 1): "queued", ("f", 2): "running", ("f", 3): "done"}
        module = mock.Mock(ENCODER=encoder)
        runs = [{"tool": "preprocess_sample", "experiment": "FlyHostel1/3X/2026-01-01_12-00-00", "pid": 9}]
        with mock.patch.dict(sys.modules, {"idtrackerai_validator_server.clip_movies": module}), \
                mock.patch.object(updater, "tool_runs", return_value=runs):
            titles = [w["title"] for w in updater.other_work(under_systemd=False)]
            self.assertIn("Encoding 2 clip chunk(s) (Leg movements / Flight)", titles)
            self.assertIn("preprocess_sample of FlyHostel1/3X/2026-01-01_12-00-00 (pid 9)", titles)
            # under systemd the cgroup lists the tools: not twice
            self.assertEqual(len(updater.other_work(under_systemd=True)), 1)


class Cgroup(unittest.TestCase):
    def test_processes_of_the_unit(self):
        """Every process of the unit's cgroup (and below) but the server and multiprocessing's resource_tracker."""
        import sys
        children = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "job"]),
                    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # multiprocessing.resource_tracker"])]
        try:
            with tempfile.TemporaryDirectory() as root:
                unit = os.path.join(root, "user.slice", "app.slice", "viewer.service")
                os.makedirs(os.path.join(unit, "sub"))
                with open(os.path.join(unit, "cgroup.procs"), "w") as f:
                    f.write("{}\n{}\n".format(os.getpid(), children[0].pid))
                with open(os.path.join(unit, "sub", "cgroup.procs"), "w") as f:
                    f.write("{}\n999999999\n".format(children[1].pid))     # a pid already gone is skipped
                found = updater.cgroup_processes(cgroup="/user.slice/app.slice/viewer.service", root=root,
                                                 self_pid=os.getpid())
            self.assertEqual([p["pid"] for p in found], [children[0].pid])
            self.assertIn("sleep(60)", found[0]["command"])
        finally:
            for child in children:
                child.kill()
                child.wait()

    def test_not_under_systemd(self):
        with mock.patch.object(updater, "systemd_unit", return_value=None):
            self.assertEqual(updater.cgroup_processes(), [])

    def test_own_cgroup(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("0::/user.slice/user-1000.slice/user@1000.service/app.slice/idtrackerai-viewer.service\n")
        try:
            self.assertEqual(updater.own_cgroup(f.name),
                             "/user.slice/user-1000.slice/user@1000.service/app.slice/idtrackerai-viewer.service")
        finally:
            os.unlink(f.name)


class UserSite(unittest.TestCase):
    def test_werkzeug_version(self):
        # Flask 2.2's test_client() reads werkzeug.__version__, which Werkzeug 3 (e.g. from ~/.local) lacks
        import werkzeug
        self.assertTrue(werkzeug.__version__)
        Flask(__name__).test_client()

    def test_first_copy_wins(self):
        rows = [["Werkzeug", "3.1.3", "/home/u/.local/lib/python3.10/site-packages", True],
                ["werkzeug", "2.2.3", "/env/lib/python3.10/site-packages", False],
                ["flask", "2.2.5", "/env/lib/python3.10/site-packages", False]]
        with mock.patch.object(updater.subprocess, "run", return_value=mock.Mock(stdout=json.dumps(rows))):
            found = updater.installed_distributions("python")
        self.assertEqual(found["werkzeug"]["version"], "3.1.3")
        self.assertTrue(found["werkzeug"]["user_site"])

    def test_shadowed_requirement_refused(self):
        installed = {"werkzeug": {"version": "2.0.0", "location": "/home/u/.local", "user_site": True},
                     "flask": {"version": "2.2.5", "location": "/env", "user_site": False}}
        run = mock.Mock(stdout=json.dumps(["werkzeug>=3", "flask>=2"]))
        with mock.patch.object(updater.subprocess, "run", return_value=run), \
                mock.patch.object(updater, "installed_distributions", return_value=installed):
            with self.assertRaisesRegex(updater.UpdateError, "user site"):
                updater.plain_requirements("python", ["x"])
            installed["werkzeug"]["user_site"] = False
            self.assertEqual(updater.plain_requirements("python", ["x"]), ["werkzeug>=3"])

    def test_requirement_name(self):
        self.assertEqual(updater._requirement_name("Flask_SQLAlchemy>=3.0.5"), "flask-sqlalchemy")
        self.assertEqual(updater._requirement_name("tomli; python_version < '3.11'"), "tomli")

    def test_detect_install_reports_it(self):
        info = updater.detect_install()
        self.assertIn("user_site", info)
        self.assertEqual(info["no_user_site"], bool(sys.flags.no_user_site))

    def test_python_command(self):
        self.assertEqual(updater.python_command("py", True), ["py", "-s"])
        self.assertEqual(updater.python_command("py", False), ["py"])
        self.assertEqual(updater.python_command("py"), ["py", "-s"] if sys.flags.no_user_site else ["py"])

    def test_no_user_site_passed_to_the_checks(self):
        # a server started with `python -s` (the systemd unit): pip and the requirement checks run the same way
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            return mock.Mock(stdout=json.dumps([]))
        with mock.patch.object(updater.subprocess, "run", side_effect=run):
            updater.plain_requirements("py", ["x"], no_user_site=True)
        self.assertEqual([c[:2] for c in calls], [["py", "-s"], ["py", "-s"]])

    def test_real_python_without_user_site(self):
        found = updater.installed_distributions(sys.executable, no_user_site=True)
        self.assertFalse(any(d["user_site"] for d in found.values()))


class WebFallback(unittest.TestCase):
    def test_rate_limited_api_reads_the_pages(self):
        class Response:
            def __init__(self, status=200, text="", headers=None, data=None):
                self.status_code, self.text, self.headers, self._data = status, text, headers or {}, data
                self.ok = status < 400

            def json(self):
                return self._data

            def raise_for_status(self):
                if not self.ok:
                    import requests
                    raise requests.HTTPError(str(self.status_code))

        atom = ('<feed><entry><link rel="alternate" href="https://github.com/r/releases/tag/v1.5.0"/>'
                '<updated>2026-11-24T18:38:02Z</updated><title>v1.5.0: Annotate pre-download</title>'
                '<content type="html">&lt;h2&gt;New&lt;/h2&gt;&lt;p&gt;text&lt;/p&gt;</content></entry></feed>')
        assets = ('<ul><li class="Box-row"><a href="/r/releases/download/v1.5.0/idtrackerai-validator-windows-1.5.0-6982294.zip">'
                  'x</a><span>sha256:' + "ab" * 32 + '</span></li></ul>')

        def get(url, **kwargs):
            if "api." in url:
                return Response(403, "API rate limit exceeded", {"X-RateLimit-Remaining": "0"})
            if url.endswith("/releases/latest"):
                return Response(302, headers={"Location": "https://github.com/r/releases/tag/v1.5.0"})
            if url.endswith(".atom"):
                return Response(200, atom)
            if "expanded_assets" in url:
                return Response(200, assets)
            return Response(404)

        session = mock.Mock()
        session.get.side_effect = get
        with mock.patch.object(updater, "_session", return_value=session):
            release = updater.latest_release()
        self.assertEqual((release["tag"], release["version"], release["source"]), ("v1.5.0", "1.5.0", "web"))
        self.assertEqual(release["name"], "v1.5.0: Annotate pre-download")
        self.assertIn("## New", release["notes"])
        self.assertEqual(release["assets"][0]["digest"], "sha256:" + "ab" * 32)
        self.assertTrue(updater.WINDOWS_ASSET_RE.match(release["assets"][0]["name"]))


if __name__ == "__main__":
    unittest.main()
