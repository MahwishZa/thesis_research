"""Small helpers shared by every command: JSON and JSONL files written atomically with LF line endings (the same bytes on
Windows and Linux), repair of a torn JSONL file, SHA-256 and MD5 fingerprints, the text cleaning of the questions and the corpus,
downloads that check their size and retry (plain URLs and Hugging Face dataset files at one commit), the .env loader and the
logger."""
import contextlib
import datetime
import hashlib
import http.client
import json
import logging
import os
import re
import ssl
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request

HF = "https://huggingface.co"
INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")      # zero-width characters and the soft hyphen


def read_jsonl(path):
    """The records of a JSONL file; a damaged line stops the command and names the file and the line."""
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except ValueError as e:
                    raise SystemExit(f"{path}, line {number}: not JSON ({e}); restore the file from Git or make it again") from e
    return records


def read_json(path):
    """The JSON in a file; a missing or damaged file stops the command and names the file (a half-written file is a rebuild, not a traceback)."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path} cannot be read as JSON ({e}); restore it from Git or make it again with the command that writes it") from e


def write_atomic(path, fill):
    """Writes the whole file or nothing: `fill(f)` writes into a temporary file in the same folder, which then replaces `path`.
    Always LF line endings."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
            fill(f)
            f.flush()
            os.fsync(f.fileno())          # on disk before it takes the old file's place, so a power cut cannot leave an empty file
        os.chmod(tmp, 0o644)              # mkstemp makes the file private; the written file is an ordinary one
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_text(path, text):
    write_atomic(path, lambda f: f.write(text))


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, records):
    """One JSON object per line, written record by record (a large corpus is never held as one string)."""
    def fill(f):
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_atomic(path, fill)


def update_json(path, key, value):
    """Sets one key of a JSON object file (created when missing) and keeps the others: the sections of a report."""
    obj = {}
    if os.path.isfile(path):
        obj = read_json(path)
    obj[key] = value
    write_json(path, obj)


def repair_jsonl(path):
    """Cuts a half-written last line off a JSONL file that only ever grows one whole line at a time (a power cut or a kill during a
    write leaves a line without its line break). Returns the number of bytes cut, 0 for a file that is whole or missing."""
    if not os.path.isfile(path):
        return 0
    size = keep = os.path.getsize(path)
    with open(path, "r+b") as f:
        while keep:                                     # backwards in blocks: the file may be gigabytes (the PMC articles)
            start = max(0, keep - (1 << 20))
            f.seek(start)
            found = f.read(keep - start).rfind(b"\n")
            keep = start + found + 1
            if found >= 0:
                break
        if keep < size:
            f.truncate(keep)
    return size - keep


def file_digest(path, algorithm="sha256"):
    """The hex digest of the bytes of a file as they are (for downloaded files; NCBI publishes MD5 values)."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


LARGE_FILE = 64 << 20          # bytes: a file this large (the 3.4 GB index, the corpus chunks) is hashed once per command, not at every check
_large_hashes = {}


def file_sha256(path):
    """SHA-256 of a file's bytes. A large file is hashed once per command: the hash is kept with the file's size and modification time and is used
    again while both are unchanged (one search check per k would otherwise read the 3.4 GB index again and again)."""
    stat = os.stat(path)
    if stat.st_size < LARGE_FILE:
        return file_digest(path)
    key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    if key not in _large_hashes:
        _large_hashes[key] = file_digest(path)
    return _large_hashes[key]


def text_sha256(path):
    """SHA-256 of a text file with its line endings read as LF, so a copy checked out on Windows has the same fingerprint."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def _normalised(text):
    """NFC, invisible characters removed, other control characters replaced by a space."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", str(text)))
    return "".join(c if c.isprintable() or c.isspace() else " " for c in text)


def clean_text(text):
    """Unicode NFC (canonical composition: no character changes its meaning), invisible characters removed, other control
    characters replaced by a space, every run of whitespace replaced by one space, trimmed. No rewording."""
    return re.sub(r"\s+", " ", _normalised(text)).strip()


NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, ssl.SSLError)
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def retrying(call, tries=4, log=None):
    """call() with up to `tries` attempts, waiting 2, 4, 8 ... seconds between them, for network failures (a cut connection, a
    timeout, a busy server). An HTTP error that retrying cannot fix (404, 403 ...) and errors on this computer are raised at once."""
    if tries < 1:
        raise ValueError("tries must be at least 1")
    for attempt in range(tries):
        try:
            return call()
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == tries - 1:
                raise
        except NETWORK_ERRORS:
            if attempt == tries - 1:
                raise
        wait = 2 ** (attempt + 1)
        if log:
            log.warning(f"network failure; attempt {attempt + 2} of {tries} in {wait} s")
        time.sleep(wait)
    raise AssertionError("unreachable: the last attempt returns or raises")


def fetch(url, path, resume=False, log=None):
    """Downloads `url` into `path` through a temporary file, retrying cut connections. The size received must equal the server's
    Content-Length, so a transfer that stops early is never taken for a whole file. A broken download leaves no file behind,
    unless `resume` is set (for large files): then the partial `.part` file is kept and the next attempt (or call) continues it."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + (".part" if resume else ".tmp")

    def attempt():
        done = os.path.getsize(tmp) if resume and os.path.exists(tmp) else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=300) as r, open(tmp, "ab" if done and r.status == 206 else "wb") as f:
                expected = r.headers.get("Content-Length") if r.headers else None
                got = 0
                while block := r.read(1 << 20):
                    f.write(block)
                    got += len(block)
            if expected is not None and got != int(expected):
                raise http.client.IncompleteRead(b"", int(expected) - got)
            os.replace(tmp, path)
        except urllib.error.HTTPError as e:
            if done and e.code == 416:                 # the .part file is whole or longer than the server's file: it can never be continued
                os.unlink(tmp)
                raise ConnectionError(f"{tmp} cannot be continued (HTTP 416): downloading {url} again") from e
            if not resume and os.path.exists(tmp):
                os.unlink(tmp)
            raise
        except BaseException:
            if not resume and os.path.exists(tmp):
                os.unlink(tmp)
            raise

    retrying(attempt, log=log)


def check_pin(path, pin):
    """Deletes a downloaded file whose SHA-256 is not the pinned one and stops, so that the next try starts with a clean download."""
    if pin and (found := file_sha256(path)) != pin:
        os.unlink(path)
        raise SystemExit(f"{path}: SHA-256 {found[:12]}..., pinned {pin[:12]}...: the download was deleted and nothing was written")


def url_download(folder, url, pin, refresh, log):
    """The local path of the file at `url`, kept untouched in `folder` and listed in its manifest.json (url, SHA-256, size, date).
    A file already there is used when its SHA-256 matches the manifest and the pin; otherwise (or with refresh) it is downloaded (resumable).
    A pinned SHA-256 (`pin`) is enforced: a download with other bytes is deleted and stops the command."""
    name = url.rsplit("/", 1)[-1]
    path, manifest_path = os.path.join(folder, name), os.path.join(folder, "manifest.json")
    manifest = {"files": {}}
    if os.path.isfile(manifest_path):
        manifest = read_json(manifest_path)
    entry = manifest["files"].get(name)
    if refresh or not (entry and entry.get("url") == url and entry["sha256"] == (pin or entry["sha256"]) and os.path.isfile(path) and file_sha256(path) == entry["sha256"]):
        log.info(f"downloading {url}")
        fetch(url, path, resume=True, log=log)
        check_pin(path, pin)
        entry = {"url": url, "sha256": file_sha256(path), "bytes": os.path.getsize(path),
                 "downloaded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        manifest["files"][name] = entry
        write_json(manifest_path, manifest)
    return path, entry


def http_bytes(url):
    def get():
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()
    return retrying(get)


def http_text(url):
    return http_bytes(url).decode("utf-8")


def http_json(url):
    return json.loads(http_text(url))


def hf_download(folder, repo, config, revision, pick, keys, pins, refresh, log):
    """({key: local path}, manifest) of files of a Hugging Face dataset, kept untouched in `folder` with a manifest.json (the
    dataset commit and each file's SHA-256). Files already there are used when the manifest matches them and the revision asked
    for; otherwise (or with refresh) they are downloaded at one commit (resumable). `pick(names, commit)` chooses {key: path in the dataset}
    from the dataset's file list. `pins` ({key: SHA-256}) are enforced: a download with other bytes is deleted and stops the command."""
    manifest_path = os.path.join(folder, "manifest.json")
    local = lambda name: os.path.join(folder, *name.split("/"))      # noqa: E731
    manifest = None
    if os.path.isfile(manifest_path) and not refresh:
        manifest = read_json(manifest_path)
        files = manifest.get("files", {})
        intact = set(files) == set(keys) and all(os.path.isfile(local(f["path"])) and file_sha256(local(f["path"])) == f["sha256"] == pins.get(key, f["sha256"])
                                                 for key, f in files.items())
        if not intact or manifest.get("repo") != repo or (revision and revision != manifest.get("revision")):
            manifest = None
    if manifest is None:
        info = http_json(f"{HF}/api/datasets/{repo}/revision/{revision or 'main'}")
        commit = info["sha"]
        manifest = {"repo": repo, "config": config, "revision": commit,
                    "downloaded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "files": {}}
        for key, name in pick([s["rfilename"] for s in info.get("siblings", [])], commit).items():
            log.info(f"downloading {name} of {repo} at {commit[:12]}")
            fetch(f"{HF}/datasets/{repo}/resolve/{commit}/{name}", local(name), resume=True, log=log)
            check_pin(local(name), pins.get(key))
            manifest["files"][key] = {"path": name, "sha256": file_sha256(local(name)), "bytes": os.path.getsize(local(name))}
        write_json(manifest_path, manifest)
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


LOCK_FILE = ".run.lock"
LOCK_SECONDS, HEARTBEAT_SECONDS = 120, 20      # a lock not touched for two minutes belongs to a command that was killed; a working command touches its lock every 20 seconds


def take_lock(folder):
    """Creates the lock file of a folder in one step (two commands started together cannot both get it) and returns its path; a killed command's lock is replaced."""
    lock = os.path.join(folder, LOCK_FILE)
    for _ in range(2):
        try:
            with open(lock, "x", encoding="utf-8", newline="\n") as f:
                f.write(f"{os.getpid()}\n")
            return lock
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if time.time() - os.path.getmtime(lock) >= LOCK_SECONDS:
                    os.remove(lock)
                    continue
            break
    raise SystemExit(f"{folder} is being written by another command. Wait for it; if that command was killed, run this one again in {LOCK_SECONDS // 60} minutes")


@contextlib.contextmanager
def locked(folder):
    """Only one command writes in `folder` at a time. The lock is kept fresh from the side, so it stays valid however long one step takes, and goes with the process."""
    os.makedirs(folder, exist_ok=True)
    lock, done = take_lock(folder), threading.Event()

    def keep_fresh():
        while not done.wait(HEARTBEAT_SECONDS):
            with contextlib.suppress(OSError):
                os.utime(lock)
    beat = threading.Thread(target=keep_fresh, daemon=True)
    beat.start()
    try:
        yield
    finally:
        done.set()
        beat.join()
        with contextlib.suppress(OSError):
            os.remove(lock)


def time_left(done, total, seconds):
    """"; about N min left" (hours from 90 minutes on) for `total` items of which `done` took `seconds`; "" when nothing is done yet."""
    if done <= 0 or seconds <= 0 or total <= done:
        return ""
    left = (total - done) * seconds / done
    return f"; about {left / 3600:.1f} h left" if left >= 5400 else f"; about {max(1, round(left / 60))} min left"


def get_logger(name):
    """A logger that prints plain messages to the screen, each after the clock time (so a long job shows its own speed)."""
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        screen = logging.StreamHandler()
        screen.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        log.addHandler(screen)
        log.propagate = False
    return log
