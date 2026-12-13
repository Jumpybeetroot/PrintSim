"""Single-writer, process-independent result storage with integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import zlib


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def code_identity(repo):
    # Include the paired host as well as the executing simulator. Compiled
    # binary, dictionary, table and captured motion hashes are keyed separately.
    import numpy
    import scipy

    def tree(root, extensions):
        h = hashlib.sha256()
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in extensions and "__pycache__" not in p.parts:
                h.update(p.relative_to(root).as_posix().encode() + b"\0")
                h.update(hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()

    return dict(
        host=tree(Path(repo) / "klippy", {".py", ".h", ".c", ".so"}),
        simulator=tree(Path(__file__).resolve().parents[1], {".py"}),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
    )


class ExperimentStore:
    """Only the coordinator writes. A committed result survives an interruption."""

    def __init__(self, path, *, readonly=False):
        self.path = Path(path)
        self.readonly = readonly

    def __enter__(self):
        if self.readonly:
            self.connection = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60
            )
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=60)
        try:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS replays(
                    id TEXT PRIMARY KEY, inputs TEXT NOT NULL, sha256 TEXT NOT NULL,
                    payload BLOB NOT NULL, created_utc TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS campaigns(
                    id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, summary BLOB NOT NULL,
                    created_utc TEXT DEFAULT CURRENT_TIMESTAMP);
            """)
            return self
        except Exception:
            self.connection.close()
            raise

    def __exit__(self, *args):
        self.connection.close()

    def lookup(self, key):
        row = self.connection.execute(
            "SELECT inputs,sha256,payload FROM replays WHERE id=?", (key,)
        ).fetchone()
        if row is None:
            return None
        manifest, expected, blob = row
        try:
            raw = zlib.decompress(blob)
            if (
                hashlib.sha256(raw).hexdigest() != expected
                or hashlib.sha256(manifest.encode()).hexdigest() != key
            ):
                raise ValueError("Checksum mismatch")
            return json.loads(raw)
        except (zlib.error, ValueError) as exc:
            raise ValueError(f"Invalid stored replay {key}") from exc

    def record(self, manifest, record):
        key = digest(manifest)
        raw = canonical(record)
        checksum = hashlib.sha256(raw).hexdigest()
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO replays(id,inputs,sha256,payload) VALUES(?,?,?,?)",
                (key, canonical(manifest).decode(), checksum, zlib.compress(raw, 3)),
            )
            if (
                self.connection.execute("SELECT changes()").fetchone()[0] == 0
                and digest(self.lookup(key)) != checksum
            ):
                raise RuntimeError(f"Non-deterministic output for replay {key}")
        return key

    def finish(self, summary):
        raw = canonical(summary)
        key = hashlib.sha256(raw).hexdigest()
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO campaigns(id,sha256,summary) VALUES(?,?,?)",
                (key, key, zlib.compress(raw, 3)),
            )
        return key


def export_replay(database, key):
    """Return a normal one-run firmware-lab payload, without launching a board."""
    if not Path(database).is_file():
        raise ValueError("Missing experiment database")
    with ExperimentStore(database, readonly=True) as store:
        obj = store.lookup(key)
        if obj is None:
            raise ValueError("Unknown replay ID")
    run = obj["run"]
    return dict(
        obj["header"], replay_id=key, runs=[run], passed=run["passed"], results_sha256=digest([run])
    )
