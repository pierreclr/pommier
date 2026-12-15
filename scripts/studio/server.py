#!/usr/bin/env python3
"""A studio page to try voice and image models: collect voices, keep characters, compare takes.

Everything is kept as plain files in one folder (voices, characters, takes with their settings),
so a take can always be regenerated. Generation is done by the scripts named in a config file,
one job at a time. Standard library only; listens on this machine only.

    STUDIO_CONFIG=studio.json python3 scripts/studio/server.py     # then open http://localhost:11481/

studio.json:
  {"python": "/path/to/venv/bin/python",
   "data": "~/Downloads/pommier-studio",
   "voice": [{"id": "moss", "label": "MOSS-TTS, this Mac", "script": ".../moss_batch.py", "model": "/models/…",
              "remote": "host:port", "token_file": "/path"}],        (remote and token_file: split script only)
   "image": [{"id": "chroma", "label": "Chroma1-HD 8-bit", "script": ".../chroma_run.py", "bits": 8,
              "env": {"CHROMA_MODEL_DIR": "/models/Chroma1-HD"}}]}
"""
import http.server
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).parent
CONFIG = json.loads(Path(os.environ.get("STUDIO_CONFIG", HERE / "studio.json")).expanduser().read_text())
DATA = Path(CONFIG.get("data", "~/Downloads/pommier-studio")).expanduser()
PORT = int(os.environ.get("STUDIO_PORT", "11481"))
PYTHON = CONFIG["python"]
for folder in ("voices", "characters", "takes"):
    (DATA / folder).mkdir(parents=True, exist_ok=True)

lock = threading.Lock()
queue = []  # ids of the takes and voices waiting, in order
wake = threading.Event()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "item"


def new_id(name):
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(name)}"


def read_all(folder):
    items = []
    for path in sorted((DATA / folder).glob("*.json"), reverse=True):
        try:
            items.append(json.loads(path.read_text()))
        except ValueError:
            pass
    return items


def save(folder, item):
    path = DATA / folder / f"{item['id']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(item, ensure_ascii=False, indent=1))
    temporary.replace(path)


def load(folder, item_id):
    path = DATA / folder / f"{slug_id(item_id)}.json"
    return json.loads(path.read_text()) if path.exists() else None


def slug_id(item_id):
    if not re.fullmatch(r"[a-z0-9-]{1,80}", item_id):
        raise ValueError("bad id")
    return item_id


def engine(kind, engine_id):
    engines = CONFIG.get(kind, [])
    return next((e for e in engines if e["id"] == engine_id), engines[0] if engines else None)


def run_process(arguments, item, folder, extra_env=None):
    """Runs one script, keeping the end of its output in the item."""
    started = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", **(extra_env or {}))
    process = subprocess.Popen(
        arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(Path(arguments[1]).parent))
    lines = []
    for line in process.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            item["log"] = lines[-12:]
            item["seconds"] = round(time.time() - started, 1)
            save(folder, item)
    code = process.wait()
    item["seconds"] = round(time.time() - started, 1)
    return code


def make_voice(voice):
    # Any engine that runs on this machine alone can encode a profile.
    spec = next(e for e in CONFIG["voice"] if not e.get("remote"))
    wav = DATA / "voices" / f"{voice['id']}.wav"
    code = run_process([PYTHON, spec["script"], "profile", str(wav), str(wav.with_suffix(".npy"))], voice, "voices")
    return code == 0 and wav.with_suffix(".npy").exists()


def make_take(take):
    kind, spec = take["kind"], engine(take["kind"], take.get("engine"))
    if kind == "voice":
        job = {"name": take["id"], "text": take["text"], "language": take.get("language") or "French"}
        if take.get("instruction"):
            job["instruction"] = take["instruction"]
        if take.get("voice"):
            job["voice"] = str(DATA / "voices" / f"{slug_id(take['voice'])}.npy")
        if take.get("temperature") not in (None, ""):
            job["temperature"] = float(take["temperature"])
        jobs = DATA / "takes" / f"{take['id']}.job.json"
        jobs.write_text(json.dumps([job], ensure_ascii=False))
        arguments = [PYTHON, spec["script"], "run", spec["model"], str(jobs), str(DATA / "takes")]
        if spec.get("remote"):
            arguments += [spec["remote"], Path(spec["token_file"]).expanduser().read_text().strip()]
        code = run_process(arguments, take, "takes")
        jobs.unlink(missing_ok=True)
        take["file"] = f"takes/{take['id']}.wav"
    else:
        out = DATA / "takes" / f"{take['id']}.png"
        arguments = [
            PYTHON, spec["script"], "--prompt", take["prompt"], "--neg", take.get("negative") or "", "--out", str(out),
            "--size", take.get("size") or "768x768", "--steps", str(int(take.get("steps") or 20)),
            "--cfg", str(float(take.get("cfg") or 4)), "--seed", str(int(take["seed"])), "--bits", str(spec.get("bits", 8)),
        ]
        code = run_process(arguments, take, "takes", spec.get("env"))
        take["file"] = f"takes/{take['id']}.png"
    return code == 0 and (DATA / take["file"]).exists()


def worker():
    while True:
        wake.wait()
        with lock:
            entry = queue.pop(0) if queue else None
            if entry is None:
                wake.clear()
                continue
        folder, item_id = entry
        item = load(folder, item_id)
        if item is None:
            continue
        item["status"] = "running"
        save(folder, item)
        try:
            ok = make_voice(item) if folder == "voices" else make_take(item)
        except Exception as error:  # a broken job must not stop the queue
            item["log"] = (item.get("log") or []) + [f"{type(error).__name__}: {error}"]
            ok = False
        item["status"] = "done" if ok else "failed"
        save(folder, item)


def enqueue(folder, item):
    item["status"] = "queued"
    save(folder, item)
    with lock:
        queue.append((folder, item["id"]))
    wake.set()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def body(self, limit=64 << 20):
        length = int(self.headers.get("Content-Length", 0))
        if length > limit:
            raise ValueError("too large")
        return self.rfile.read(length)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/state":
            engines = {kind: [{"id": e["id"], "label": e["label"]} for e in CONFIG.get(kind, [])] for kind in ("voice", "image")}
            return self.reply(200, {
                "engines": engines, "data": str(DATA), "voices": read_all("voices"),
                "characters": read_all("characters"), "takes": read_all("takes")[:200],
            })
        if path.startswith("/files/"):
            target = (DATA / urllib.parse.unquote(path[len("/files/"):])).resolve()
            if DATA.resolve() not in target.parents or not target.is_file():
                return self.reply(404, {"error": "not found"})
            kinds = {".wav": "audio/wav", ".png": "image/png", ".json": "application/json"}
            return self.reply(200, target.read_bytes(), kinds.get(target.suffix, "application/octet-stream"))
        return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        try:
            if url.path == "/api/voices":
                # The body is the sound itself, in any format afconvert reads.
                name = query.get("name", ["voice"])[0]
                voice = {"id": new_id(name), "name": name, "text": query.get("text", [""])[0],
                         "engine": query.get("engine", [""])[0], "file": ""}
                extension = slug(query.get("ext", ["wav"])[0])
                source = DATA / "voices" / f"{voice['id']}.source.{extension}"
                source.write_bytes(self.body())
                wav = DATA / "voices" / f"{voice['id']}.wav"
                done = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(source), str(wav)],
                    capture_output=True, text=True)
                source.unlink(missing_ok=True)
                if done.returncode != 0:
                    return self.reply(400, {"error": "this sound could not be read: " + done.stderr.strip()[-200:]})
                voice["file"] = f"voices/{voice['id']}.wav"
                enqueue("voices", voice)
                return self.reply(200, voice)
            data = json.loads(self.body(1 << 20) or b"{}")
            if url.path == "/api/characters":
                character = {
                    "id": slug_id(data["id"]) if data.get("id") else new_id(data.get("name", "character")),
                    "name": data.get("name", "character"), "description": data.get("description", ""),
                    "negative": data.get("negative", ""), "seed": data.get("seed"),
                }
                save("characters", character)
                return self.reply(200, character)
            if url.path == "/api/takes":
                kind = "image" if data.get("kind") == "image" else "voice"
                take = dict(data, kind=kind, id=new_id(data.get("label") or kind))
                if kind == "image" and take.get("seed") in (None, ""):
                    take["seed"] = random.randrange(1, 2**31)
                enqueue("takes", take)
                return self.reply(200, take)
        except (ValueError, KeyError) as error:
            return self.reply(400, {"error": str(error)})
        return self.reply(404, {"error": "not found"})

    def do_DELETE(self):
        parts = urllib.parse.urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "api" and parts[1] in ("voices", "characters", "takes"):
            try:
                item_id = slug_id(parts[2])
            except ValueError:
                return self.reply(400, {"error": "bad id"})
            for path in (DATA / parts[1]).glob(f"{item_id}.*"):
                path.unlink()
            return self.reply(200, {})
        return self.reply(404, {"error": "not found"})


if __name__ == "__main__":
    # Jobs that were waiting or running when the server stopped did not finish.
    for folder in ("voices", "takes"):
        for item in read_all(folder):
            if item.get("status") in ("queued", "running"):
                item["status"] = "failed"
                item["log"] = (item.get("log") or []) + ["interrupted: the studio was stopped"]
                save(folder, item)
    threading.Thread(target=worker, daemon=True).start()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Studio: http://localhost:{PORT}/  (files in {DATA})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
