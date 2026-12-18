import os
import pathlib
import re
import shutil
import subprocess
import sys
from setuptools import setup, find_packages
from setuptools.command.build_py import build_py

HERE = pathlib.Path(__file__).parent.resolve()
CLIENT_DIR = HERE / "idtrackerai-validator-client"
FRONTEND_DST = HERE / "idtrackerai_validator_server" / "frontend"

with open(HERE / "README.md", encoding="utf-8") as fh:
    LONG_DESCRIPTION = fh.read()


GITHUB = "https://github.com/shaliulab"

# Dependencies that are git submodules here, pinned to the commit each submodule points at (flyhostel's
# own submodules for imgstore). Bump them together with the submodule: `git ls-tree HEAD <path>`, and for
# imgstore `git -C flyhostel ls-tree HEAD libraries/imgstore`. setup.py prefers the gitlink when it can
# read it (a git checkout) and warns when it differs from the pin below.
PINS = {
    # React client, built with npm into idtrackerai_validator_server/frontend (BuildWithFrontend)
    "idtrackerai-validator-client": "733b9b0be2a33ec4d3f5c58465dc4b14fe2735e5",
    "flyhostel": "f0f9e18d42a79f5f7c2aa1c2aa73321e96efcbbf",
    # flyhostel/libraries/imgstore: flyhostel needs >= 0.4.23, PyPI has 0.4.19
    "flyhostel/libraries/imgstore": "25645ce11993be054e4f4e2d81b0fa25bef5432b",
}


def _gitlink(path):
    """Commit a submodule points at in this checkout (None outside a git checkout)."""
    parent, name = os.path.split(path)
    try:
        out = subprocess.run(["git", "-C", str(HERE / parent), "ls-tree", "HEAD", name],
                             capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[2] if len(out) >= 3 and out[1] == "commit" else None


def pinned(path):
    commit = _gitlink(path)
    if commit is None:
        return PINS[path]
    if commit != PINS[path]:
        sys.stderr.write("warning: {} points at {} but setup.py pins {}: using the submodule's commit "
                         "(update PINS)\n".format(path, commit, PINS[path]))
    return commit


def _checked_out(path):
    return (path / "setup.py").exists() or (path / "pyproject.toml").exists()


def dependency(dist_name, path, url, extras=None):
    """PEP 508 direct reference: the submodule checkout when it is there (the lab's workflow, so local
    changes are installed), else `url` (fetched by pip: `pip install .` from a clone without submodules).

    The checkout's path ends up in the wheel: fine for `pip install .`, but a wheel for other computers must
    be built with `python -m build` (no --wheel: from the sdist, which has no submodules, so `url`).

    Absolute path required: pip resolves relative paths against the working directory, not this file.
    `dist_name` must match the name declared in that package's own setup.py, or pip rejects it as a
    metadata mismatch.
    """
    name = "{}[{}]".format(dist_name, ",".join(extras)) if extras else dist_name
    return "{} @ {}".format(name, path.as_uri() if _checked_out(path) else url)


# The default install (`pip install .`): the Group viewer, the Annotate tab and the Drive exchange tab, and
# with flyhostel / idtrackerai / imgstore also the analysis tabs that need nothing else (Ethograms, PE, Pose, QC,
# Overview, ...). flyhostel is fetched from the lab's GitHub as an archive (public, no ssh key needed).
# The Group viewer needs flyhostel for sleep bouts / interactions (utils.py) and the incubator readings
# (environment.py), idtrackerai for the contours; the Annotate tab idtrackerai for the boxes proposed from
# the segmented blobs (box_annotations / app._default_contours), flyhostel's pyarrow for the scenes'
# coverage; the Drive exchange needs the rclone executable (not a Python package: https://rclone.org) and
# idtrackerai to segment the contours of a minimal bundle (exchange_bundle.py).
# compat.py still lets the server run without flyhostel / idtrackerai / imgstore (those tabs grayed out),
# e.g. `pip install --no-deps .` over the requirements below minus those three.
install_requires = [
    "flask>=2.2.5",
    "sqlalchemy>=2.0.0",
    "flask_cors>=4.0.0",
    "pandas>=1.3.5",
    "numpy>=1.21.6,<2",
    # frames are read with OpenCV (lite_store.py). The headless variant, as flyhostel declares it
    # (opencv-python-headless<4): the resolver picks one copy for both.
    "opencv-python-headless<5",
    # identity colours without idtrackerai (compat.get_spaced_colors)
    "matplotlib",
    "webcolors",
    "h5py",
    "waitress",
    "cheroot",
    "pyyaml",
    "psutil",
    "requests",
    # continuity.py (the Annotate tab's continuity proposal)
    "scipy",
    # box_annotations.scene_coverage (also required by flyhostel)
    "pyarrow",
    # rois.py reads idtrackerai v5 .toml settings; tomllib is stdlib from 3.11 on.
    "tomli; python_version < '3.11'",
    # Imported at startup through flyhostel but declared by neither it
    # (plotly: flyhostel.data.pose.ethogram.plot) nor ethoscopy (tabulate and
    # hmmlearn: behavpy_HMM_class; astropy: behavpy_periodogram_class;
    # PyWavelets: misc.periodogram_functions).
    "plotly",
    "tabulate",
    "hmmlearn",
    "astropy",
    "PyWavelets",
    # flyhostel's setup.py installs ethoscopy and idtrackerai (the [idtrackerai] extra; idtrackerai requires
    # torch and torchvision). From a GitHub archive (no .git, no submodules) it requires them as archives of
    # their pinned commits (flyhostel >= bf2f068), all public repositories: no git, ssh key or access to the
    # lab's private repositories is needed. (Before, it was a git+ URL cloning every submodule recursively,
    # private ones included, with an abbreviated commit so pip would not cache a wheel holding
    # `file:///tmp/pip-install-…` URLs of its submodules.)
    dependency("flyhostel", HERE / "flyhostel",
               "{}/flyhostel/archive/{}.tar.gz".format(GITHUB, pinned("flyhostel")), extras=["idtrackerai"]),
    # flyhostel requires a version newer than the latest on PyPI (0.4.19). An archive: imgstore's own
    # submodule (tests/data) is private and not needed to install it.
    dependency("imgstore-shaliulab", HERE / "flyhostel" / "libraries" / "imgstore",
               "{}/imgstore/archive/{}.tar.gz".format(GITHUB, pinned("flyhostel/libraries/imgstore"))),
]

extras_require = {
    # the SLEAP labels tab (sleap_labels.py, sleap_train.py); 0.9.5 checked: its .slp files load
    # unchanged in SLEAP 1.3.3 (sleap-label)
    "sleap": ["sleap-io==0.9.5"],
    # kept so the former commands still work: [annotator] is now the default install
    "annotator": [],
}
extras_require["full"] = extras_require["sleap"]


def _client_source():
    """Folder with the client's package.json: the submodule when it is checked out, else a clone of the
    pinned commit in build/ (kept, so later installs reuse it)."""
    if (CLIENT_DIR / "package.json").exists():
        return CLIENT_DIR
    commit = pinned("idtrackerai-validator-client")
    clone = HERE / "build" / "idtrackerai-validator-client-{}".format(commit[:12])
    if (clone / "package.json").exists():
        return clone
    git = shutil.which("git")
    if git is None:
        raise SystemExit("The web interface is not built and git is missing: install git, or run "
                         "git submodule update --init idtrackerai-validator-client")
    sys.stderr.write("Fetching the web interface (idtrackerai-validator-client {})\n".format(commit[:12]))
    tmp = clone.with_name(clone.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    url = "{}/idtrackerai-validator-client.git".format(GITHUB)
    for args in (["init", "-q"], ["fetch", "-q", "--depth", "1", url, commit], ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.check_call([git, "-C", str(tmp), *args])
    tmp.rename(clone)
    return clone


# The release's prebuilt web interface (scripts/make_frontend_asset.sh, attached to every GitHub release):
# installing from a tag's source archive (`pip install .../archive/refs/tags/vX.Y.Z.tar.gz`, what the app's
# Check for updates shows and runs) downloads it instead of building the client with npm, so the computer
# needs no Node.js. Same variables as the app's updater (lab_paths.py), so tests point them at a stand-in.
UPDATE_REPO = os.environ.get("VALIDATOR_UPDATE_REPO", "shaliulab/idtrackerai-validator-server")
UPDATE_API = os.environ.get("VALIDATOR_UPDATE_API", "https://api.github.com").rstrip("/")
UPDATE_WEB = os.environ.get("VALIDATOR_UPDATE_WEB", "https://github.com").rstrip("/")
FRONTEND_ASSET_RE = re.compile(r"^idtrackerai-validator-frontend-(?P<version>[^-]+)(-(?P<commit>[0-9a-f]+))?\.tar\.gz$")
# vite 6 (the client's build tool): node ^18 || ^20 || >=22; an older node fails with "SyntaxError:
# Unexpected reserved word" after EBADENGINE warnings
NODE_MIN = (18, 0)


def archive_commit():
    """Commit of a `git archive` (GitHub's tag / branch archives): ARCHIVE_COMMIT holds $Format:%H$, which
    git archive replaces (.gitattributes export-subst). None in a checkout or an sdist."""
    try:
        text = (HERE / "ARCHIVE_COMMIT").read_text().strip()
    except OSError:
        return None
    return text if re.fullmatch(r"[0-9a-f]{40}", text) else None


def _http_get(url, accept=None):
    import urllib.request
    headers = {"User-Agent": "idtrackerai-validator-setup"}
    if accept:
        headers["Accept"] = accept
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith(UPDATE_API):
        headers["Authorization"] = "Bearer " + token
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        return response.read()


def release_frontend_assets(tag):
    """[{name, url, size, digest}] of the release's frontend assets: GitHub's API, else (rate limited,
    offline API) the release's asset list page."""
    import json
    try:
        data = json.loads(_http_get("{}/repos/{}/releases/tags/{}".format(UPDATE_API, UPDATE_REPO, tag),
                                    "application/vnd.github+json"))
        return [{"name": a["name"], "url": a["browser_download_url"], "size": a.get("size"), "digest": a.get("digest")}
                for a in data.get("assets", []) if FRONTEND_ASSET_RE.match(a["name"])]
    except Exception as error:   # noqa: BLE001 — try the web page
        sys.stderr.write("GitHub API: {} ({}): reading the release page\n".format(error.__class__.__name__, error))
    page = _http_get("{}/{}/releases/expanded_assets/{}".format(UPDATE_WEB, UPDATE_REPO, tag)).decode("utf-8", "replace")
    names = sorted(set(re.findall(r"idtrackerai-validator-frontend-[^\"'/<>\s]+?\.tar\.gz", page)))
    return [{"name": n, "url": "{}/{}/releases/download/{}/{}".format(UPDATE_WEB, UPDATE_REPO, tag, n), "size": None,
             "digest": None} for n in names if FRONTEND_ASSET_RE.match(n)]


def pick_frontend_asset(assets, version, commit=None):
    """The asset of this version, the one of this commit first when the archive says which."""
    mine = []
    for asset in assets:
        match = FRONTEND_ASSET_RE.match(asset["name"])
        if match and match.group("version") == version:
            mine.append((match.group("commit"), asset))
    for asset_commit, asset in mine:
        if commit and asset_commit and commit.startswith(asset_commit):
            return asset
    return mine[0][1] if mine else None


def install_frontend_asset(asset, dest):
    """Download, check (size, sha256 when GitHub gives them), extract safely into dest (replaced)."""
    import hashlib
    import io
    import tarfile
    data = _http_get(asset["url"])
    if asset.get("size") and len(data) != asset["size"]:
        raise RuntimeError("{}: {} bytes downloaded, GitHub lists {}".format(asset["name"], len(data), asset["size"]))
    algorithm, _, expected = (asset.get("digest") or "").partition(":")
    if algorithm == "sha256" and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("{}: sha256 differs from GitHub's".format(asset["name"]))
    tmp = dest.with_name(dest.name + ".download")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    root = os.path.realpath(tmp)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        for member in t.getmembers():
            target = os.path.realpath(os.path.join(root, member.name))
            if (target != root and not target.startswith(root + os.sep)) or not (member.isfile() or member.isdir()):
                raise RuntimeError("{}: unexpected member {}".format(asset["name"], member.name))
        t.extractall(tmp)
    if not (tmp / "index.html").exists():
        shutil.rmtree(tmp)
        raise RuntimeError("{} has no index.html".format(asset["name"]))
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)


def frontend_from_release(version):
    """Outside a git checkout (a source archive pip downloaded): put the release's prebuilt web interface in
    place. True when done; False when there is no such release / asset or it cannot be fetched (npm then)."""
    if (HERE / ".git").exists() or os.environ.get("VALIDATOR_FRONTEND_ASSET", "1") == "0":
        return False
    tag = "v" + version
    try:
        asset = pick_frontend_asset(release_frontend_assets(tag), version, archive_commit())
        if asset is None:
            sys.stderr.write("Release {} has no prebuilt web interface: building it with npm\n".format(tag))
            return False
        sys.stderr.write("Using the release's prebuilt web interface {}\n".format(asset["url"]))
        install_frontend_asset(asset, FRONTEND_DST)
    except Exception as error:   # noqa: BLE001 — not a release, offline, ...: build it instead
        sys.stderr.write("No prebuilt web interface for {} ({}: {}): building it with npm\n".format(
            tag, error.__class__.__name__, error))
        return False
    (FRONTEND_DST / "CLIENT_COMMIT").write_text(pinned("idtrackerai-validator-client") + "\n")
    return True


def node_version(npm):
    """(major, minor) of the node next to npm (else on PATH), with its path; (None, path or None) when unknown."""
    node = shutil.which("node", path=os.path.dirname(npm)) or shutil.which("node")
    if node is None:
        return None, None
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, node
    match = re.match(r"v?(\d+)\.(\d+)", out)
    return ((int(match.group(1)), int(match.group(2))) if match else None), node


NODE_HELP = ("Building the web interface needs Node.js >= {}.{} ({}). Install a recent one, e.g. "
             "`conda install -c conda-forge nodejs=20` in this env, or install a released version: "
             "pip install \"idtrackerai_validator_server @ {}/{}/archive/refs/tags/v<version>.tar.gz\" "
             "uses the release's prebuilt web interface and needs no Node.js.")


class BuildWithFrontend(build_py):
    """Build the React client if its assets aren't already present.

    When the assets are already present (built by build_frontend.sh or an earlier run), this is a
    no-op and npm is never needed, unless they were built here from another pinned commit of the
    client (frontend/CLIENT_COMMIT: e.g. after a git pull). Otherwise, from a source archive (no .git:
    pip install of a tag's archive), the release's prebuilt web interface is downloaded
    (`frontend_from_release`); else, or when the release has none, the client is built with npm (Node.js
    >= 18, checked first) from the submodule or, when the submodule is not checked out, from a clone of its
    pinned commit.
    """

    def run(self):
        stamp = FRONTEND_DST / "CLIENT_COMMIT"     # written when built here, from a pinned commit
        stale = stamp.exists() and stamp.read_text().strip() != pinned("idtrackerai-validator-client")
        if (stale or not (FRONTEND_DST / "index.html").exists()) and not frontend_from_release(self.distribution.get_version()):
            npm = shutil.which("npm")
            if npm is None:
                raise SystemExit(NODE_HELP.format(*NODE_MIN, "npm not found", UPDATE_WEB, UPDATE_REPO))
            version, node = node_version(npm)
            if version is None or version < NODE_MIN:
                found = "found {} at {}".format("v{}.{}".format(*version) if version else "an unknown version", node) \
                    if node else "node not found next to {}".format(npm)
                raise SystemExit(NODE_HELP.format(*NODE_MIN, found, UPDATE_WEB, UPDATE_REPO))
            source = _client_source()
            subprocess.check_call([npm, "ci", "--no-audit", "--no-fund"], cwd=source)
            subprocess.check_call([npm, "run", "build"], cwd=source)
            if FRONTEND_DST.exists():
                shutil.rmtree(FRONTEND_DST)
            shutil.copytree(source / "build", FRONTEND_DST)
            if source != CLIENT_DIR:   # a submodule checkout may hold local changes: no stamp
                stamp.write_text(pinned("idtrackerai-validator-client") + "\n")
        super().run()



setup(
    name='idtrackerai_validator_server',
    version='1.38.1',
    author='Antonio Ortega',
    author_email='antonio.ortega@kuleuven.be',
    description='An easy to use viewer of flyhostel data',
    long_description=LONG_DESCRIPTION,
    long_description_content_type='text/markdown',
    url='https://github.com/shaliulab/idtrackerai-validator-server',
    packages=find_packages(include=["idtrackerai_validator_server*"]),
    include_package_data=True,
    package_data={
        "idtrackerai_validator_server": ["frontend/*", "frontend/**/*", "templates/*"],
    },
    classifiers=[
        'Programming Language :: Python :: 3',
    ],
    license="MIT",
    python_requires='>=3.10',
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        'console_scripts': [
            "start-idtrackerai-validator-server=idtrackerai_validator_server.main:main",
        ],
    },
    cmdclass={"build_py": BuildWithFrontend},
)
