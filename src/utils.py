"""Small helpers shared by every command: JSON and JSONL files written atomically with LF line endings (the same bytes on
Windows and Linux), SHA-256 fingerprints, the text cleaning of the questions and the corpus, downloads (plain URLs and Hugging Face dataset files at one commit), the .env loader and
the logger."""
import datetime
import hashlib
import json
import logging
import os
import re
import tempfile
import unicodedata
import urllib.request

HF = "https://huggingface.co"
INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")      # zero-width characters and the soft hyphen


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_text(path, text):
    """Writes the whole file or nothing: a temporary file in the same folder, then a rename. Always LF line endings."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.chmod(tmp, 0o644)              # mkstemp makes the file private; the written file is an ordinary one
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, records):
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def file_sha256(path):
    """SHA-256 of the bytes as they are (for downloaded files)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(path):
    """SHA-256 of a text file with its line endings read as LF, so a copy checked out on Windows has the same fingerprint."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def clean_text(text):
    """Unicode NFC (canonical composition: no character changes its meaning), invisible characters removed, other control
    characters replaced by a space, every run of whitespace replaced by one space, trimmed. No rewording."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", str(text)))
    text = "".join(c if c.isprintable() or c.isspace() else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def fetch(url, path):
    """Downloads `url` into `path` through a temporary file: a broken download leaves neither file behind."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    try:
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def http_json(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_download(folder, repo, config, revision, pick, keys, pins, refresh, log):
    """({key: local path}, manifest) of files of a Hugging Face dataset, kept untouched in `folder` with a manifest.json (the
    dataset commit and each file's SHA-256). Files already there are used when the manifest matches them and the revision asked
    for; otherwise (or with refresh) they are downloaded at one commit. `pick(names, commit)` chooses {key: path in the dataset}
    from the dataset's file list. `pins` ({key: SHA-256}) are enforced: other bytes stop the command."""
    manifest_path = os.path.join(folder, "manifest.json")
    local = lambda name: os.path.join(folder, *name.split("/"))      # noqa: E731
    manifest = None
    if os.path.isfile(manifest_path) and not refresh:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        files = manifest.get("files", {})
        intact = set(files) == set(keys) and all(os.path.isfile(local(f["path"])) and file_sha256(local(f["path"])) == f["sha256"]
                                                 for f in files.values())
        if not intact or manifest.get("repo") != repo or (revision and revision != manifest.get("revision")):
            manifest = None
    if manifest is None:
        info = http_json(f"{HF}/api/datasets/{repo}/revision/{revision or 'main'}")
        commit = info["sha"]
        manifest = {"repo": repo, "config": config, "revision": commit,
                    "downloaded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "files": {}}
        for key, name in pick([s["rfilename"] for s in info.get("siblings", [])], commit).items():
            log.info(f"downloading {name} of {repo} at {commit[:12]}")
            fetch(f"{HF}/datasets/{repo}/resolve/{commit}/{name}", local(name))
            manifest["files"][key] = {"path": name, "sha256": file_sha256(local(name)), "bytes": os.path.getsize(local(name))}
        write_json(manifest_path, manifest)
    for key, f in manifest["files"].items():
        if pins.get(key) and f["sha256"] != pins[key]:
            raise SystemExit(f"{repo} {key}: SHA-256 {f['sha256'][:12]}..., pinned {pins[key][:12]}...: nothing was written")
    return {key: local(f["path"]) for key, f in manifest["files"].items()}, manifest


def load_env(path=".env"):
    """Puts the NAME=value lines of a local .env file into the environment (a variable already set keeps its value). Blank lines
    and # comments are skipped, quotes around a value are removed, a missing file is fine. Returns the numbers of the lines that
    could not be used (never the lines themselves: they may hold a key)."""
    unusable = []
    if not os.path.isfile(path):
        return unusable
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, value = (part.strip() for part in line.partition("="))
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if not (name and value):
                unusable.append(number)
            elif not os.environ.get(name, "").strip():
                os.environ[name] = value
    return unusable


def get_logger(name):
    """A logger that prints plain messages to the screen."""
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        screen = logging.StreamHandler()
        screen.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(screen)
        log.propagate = False
    return log
