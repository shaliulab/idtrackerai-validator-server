"""A stand-in for GitHub's release pages and API, for the update tests (VALIDATOR_UPDATE_API / _WEB pointed at it).

    python tests/mock_github.py CONFIG.json [--port 0]       (prints "port N" once it listens)

CONFIG: {"repo": "lab/validator", "latest": "v1.0.1", "releases": [{"tag": "v1.0.1", "notes": "...",
"archive": "/path/v1.0.1.tar.gz", "assets": ["/path/idtrackerai-validator-frontend-1.0.1-abc1234.tar.gz"]}]}.
The file is read again on every request, so a test changes the latest release by rewriting it.

Serves what updater.py and setup.py read: /repos/<repo>/releases/latest and /tags/<tag> (API JSON, with
size and sha256 digest per asset), /<repo>/releases/latest (redirect), /<repo>/releases/expanded_assets/<tag>,
/<repo>/releases/download/<tag>/<name> and /<repo>/archive/refs/tags/<tag>.tar.gz (the source archive pip
installs).
"""
import argparse
import hashlib
import http.server
import json
import os
import sys
import urllib.parse


def handler_for(config_path):

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("mock_github: " + fmt % args + "\n")

        def config(self):
            with open(config_path, encoding="utf-8") as f:
                return json.load(f)

        def base(self):
            return "http://{}".format(self.headers.get("Host"))

        def release(self, cfg, tag):
            for rel in cfg["releases"]:
                if rel["tag"] == tag:
                    return rel
            return None

        def api(self, cfg, rel):
            assets = []
            for path in rel.get("assets", []):
                with open(path, "rb") as f:
                    data = f.read()
                name = os.path.basename(path)
                assets.append({"name": name, "size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
                               "browser_download_url": "{}/{}/releases/download/{}/{}".format(
                                   self.base(), cfg["repo"], rel["tag"], name)})
            return {"tag_name": rel["tag"], "name": rel.get("name", rel["tag"]), "body": rel.get("notes", ""),
                    "html_url": "{}/{}/releases/tag/{}".format(self.base(), cfg["repo"], rel["tag"]),
                    "published_at": rel.get("published_at", "2026-12-16T12:00:00Z"), "assets": assets}

        def send(self, code, body=b"", kind="application/json", headers=None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def file(self, path):
            if not path or not os.path.isfile(path):
                return self.send(404, b'{"message": "Not Found"}')
            with open(path, "rb") as f:
                self.send(200, f.read(), "application/octet-stream")

        def do_GET(self):   # noqa: N802
            cfg = self.config()
            repo = cfg["repo"]
            path = urllib.parse.urlparse(self.path).path
            api = "/repos/{}/releases/".format(repo)
            web = "/{}/".format(repo)
            if path.startswith(api):
                rest = path[len(api):]
                tag = cfg["latest"] if rest == "latest" else rest[len("tags/"):] if rest.startswith("tags/") else None
                rel = self.release(cfg, tag) if tag else None
                if rel is None:
                    return self.send(404, b'{"message": "Not Found"}')
                return self.send(200, json.dumps(self.api(cfg, rel)).encode())
            if path.startswith(web):
                rest = path[len(web):]
                if rest == "releases/latest":
                    return self.send(302, headers={"Location": "{}/{}/releases/tag/{}".format(self.base(), repo, cfg["latest"])})
                if rest.startswith("releases/expanded_assets/"):
                    rel = self.release(cfg, rest.rsplit("/", 1)[1])
                    if rel is None:
                        return self.send(404)
                    items = "".join('<li><a href="/{}/releases/download/{}/{}">x</a></li>'.format(
                        repo, rel["tag"], os.path.basename(p)) for p in rel.get("assets", []))
                    return self.send(200, "<ul>{}</ul>".format(items).encode(), "text/html")
                if rest.startswith("releases/download/"):
                    _, _, tag, name = rest.split("/", 3)
                    rel = self.release(cfg, tag) or {}
                    match = [p for p in rel.get("assets", []) if os.path.basename(p) == name]
                    return self.file(match[0] if match else None)
                if rest.startswith("archive/refs/tags/") and rest.endswith(".tar.gz"):
                    rel = self.release(cfg, rest[len("archive/refs/tags/"):-len(".tar.gz")]) or {}
                    return self.file(rel.get("archive"))
            if path == "/releases.atom" or path.endswith("/releases.atom"):
                return self.send(200, b"<feed></feed>", "application/atom+xml")
            return self.send(404, b'{"message": "Not Found"}')

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(os.path.abspath(args.config)))
    print("port {}".format(server.server_port), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
