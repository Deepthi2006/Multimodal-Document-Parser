# blockchain.py
import os
import json
import time
import hashlib
from typing import List, Optional

AUDIT_LOG_PATH = "audit_log.jsonl"   # one JSON entry per line
ANCHOR_LOG_PATH = "anchors.log"      # Merkle roots over time


def _ensure_files():
    """Make sure audit and anchor files exist."""
    if not os.path.exists(AUDIT_LOG_PATH):
        with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
            f.write("")
    if not os.path.exists(ANCHOR_LOG_PATH):
        with open(ANCHOR_LOG_PATH, "w", encoding="utf-8") as f:
            f.write("")


def record_audit(username: str, action: str, doc_hash: str):
    """
    Append an audit entry.

    Only stores:
      - username
      - action ("upload", "chat", etc.)
      - doc_hash (SHA-256 of document bytes or combined bytes)
      - timestamp
      - entry hash (self-hash)
    """
    _ensure_files()
    entry = {
        "ts": time.time(),
        "user": username,
        "action": action,
        "doc_hash": doc_hash or "",
    }
    # Self-hash of the entry (excluding the hash field itself)
    base_str = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    entry_hash = hashlib.sha256(base_str.encode("utf-8")).hexdigest()
    entry["hash"] = entry_hash

    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")


def _load_all_hashes() -> List[str]:
    """Load all entry hashes from the audit log."""
    _ensure_files()
    hashes = []
    with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                h = obj.get("hash")
                if h:
                    hashes.append(h)
            except Exception:
                continue
    return hashes


def compute_merkle_root(hashes: List[str]) -> Optional[str]:
    """
    Compute a simple Merkle root from a list of hashes.
    If hashes is empty, returns None.
    """
    if not hashes:
        return None

    level = hashes[:]
    while len(level) > 1:
        new_level = []
        for i in range(0, len(level), 2):
            left = level[i]
            if i + 1 < len(level):
                right = level[i + 1]
            else:
                right = left  # duplicate last if odd
            combined = left + right
            new_level.append(hashlib.sha256(combined.encode("utf-8")).hexdigest())
        level = new_level
    return level[0]


def anchor_latest_merkle_root():
    """
    Compute Merkle root of all audit entries and append it to anchors.log.
    This gives you an append-only, tamper-evident chain of roots over time.
    """
    _ensure_files()
    hashes = _load_all_hashes()
    root = compute_merkle_root(hashes)
    if not root:
        return

    ts = int(time.time())
    line = f"{ts},{root}\n"
    with open(ANCHOR_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)
