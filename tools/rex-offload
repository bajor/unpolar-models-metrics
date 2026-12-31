#!/usr/bin/env python3
"""Offload Rust and Linux-testable commands to linux-opt-host over Rex, plus macOS preflight (ADR-0100)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

HOST_ENV_VAR = "UNPOLAR_LINUX_HOST"
REPOS_ROOT_ENV_VAR = "UNPOLAR_LINUX_REPOS_ROOT"
MIN_FREE_GIB_ENV_VAR = "UNPOLAR_MAC_MIN_FREE_GIB"
APPLE_DEV_ROOT_ENV_VAR = "APPLE_DEV_ROOT"
DEFAULT_MIN_FREE_GIB = 15.0
DEFAULT_CRITICAL_FREE_GIB = 5.0
DEFAULT_MAX_AGE_HOURS = 12.0
BYTES_PER_GIB = 1024**3
HOST_RE = re.compile(r"^[A-Za-z0-9._:@/-]+$")
OWNED_SESSION_PREFIX = "rex-offload-"
FORBIDDEN_MAC_RUST_BINS = ("rustc", "cargo", "rustup", "rust-analyzer", "rust-analyzer-mcp")
WARM_CACHE_EXCLUDES = (
    "node_modules",
    "target",
    ".venv",
    ".pnpm-store",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
)
PREFLIGHT_TOOLS = ("rustc", "cargo", "rust-analyzer", "python3", "node", "pnpm", "git", "flock", "tar")


@dataclass(frozen=True)
class OffloadConfig:
    host: str
    repo_root: Path
    repo_name: str
    origin_url: str
    remote_repos_root: str
    sync: bool
    command: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.host or not HOST_RE.fullmatch(self.host):
            raise ValueError(
                f"Invalid or missing Rex host '{self.host}'. "
                f"Set {HOST_ENV_VAR} (outside git) or pass --host <rex-host>."
            )
        if not self.repo_name or "/" in self.repo_name or ".." in self.repo_name:
            raise ValueError(f"Invalid repository name: {self.repo_name!r}")
        if not self.command:
            raise ValueError("Command must not be empty.")


def run_cmd(args: list[str], cwd: Path | None = None, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=check)


def run_cmd_bytes(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, cwd=cwd, text=False, capture_output=True, check=False)


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / BYTES_PER_GIB


def validate_mac_thresholds(min_free_gib: float, critical_free_gib: float, max_age_hours: float) -> None:
    for name, value in (
        ("min_free_gib", min_free_gib),
        ("critical_free_gib", critical_free_gib),
        ("max_age_hours", max_age_hours),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid {name}={value!r}: must be a finite non-negative number.")
    if max_age_hours == 0.0:
        raise ValueError("Invalid max_age_hours=0: must be > 0.")
    if critical_free_gib > min_free_gib:
        raise ValueError(
            f"Invalid thresholds: critical_free_gib ({critical_free_gib}) > min_free_gib ({min_free_gib})."
        )


def _newest_mtime(path: Path) -> float:
    newest = path.lstat().st_mtime
    if path.is_dir() and not path.is_symlink():
        for dp, _, fns in os.walk(path):
            try:
                newest = max(newest, os.lstat(dp).st_mtime)
            except OSError:
                pass
            for fn in fns:
                try:
                    newest = max(newest, os.lstat(os.path.join(dp, fn)).st_mtime)
                except OSError:
                    pass
    return newest


def prune_stale_children(root: Path, cutoff_epoch: float) -> int:
    if not root.is_dir():
        return 0
    removed = 0
    for child in list(root.iterdir()):
        try:
            mtime = _newest_mtime(child)
        except OSError:
            continue
        if mtime >= cutoff_epoch:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
        removed += 1
    return removed


def cleanup_mac_stale_artifacts(home: Path, apple_dev_root: Path | None, max_age_hours: float) -> int:
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0
    sim_devices = home / "Library/Developer/CoreSimulator/Devices"
    if sim_devices.is_dir():
        for dev in sim_devices.iterdir():
            dead_dir = dev / "data/Library/Caches/com.apple.containermanagerd/Dead"
            removed += prune_stale_children(dead_dir, cutoff)
    removed += prune_stale_children(home / ".cache/unpolar-unittest", cutoff)
    removed += prune_stale_children(home / "Library/Logs/DiagnosticReports", cutoff)
    removed += prune_stale_children(home / ".npm/_cacache", cutoff)
    if apple_dev_root is not None:
        for sub in ("builds", "artifacts"):
            removed += prune_stale_children(apple_dev_root / sub, cutoff)
    if shutil.which("xcrun"):
        run_cmd(["xcrun", "simctl", "delete", "unavailable"])
    return removed


def run_mac_preflight(
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    critical_free_gib: float = DEFAULT_CRITICAL_FREE_GIB,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
    home: Path | None = None,
    apple_dev_root: Path | None = None,
) -> int:
    try:
        validate_mac_thresholds(min_free_gib, critical_free_gib, max_age_hours)
    except ValueError as exc:
        print(f"ERROR (ADR-0100): {exc}", file=sys.stderr)
        return 2

    if sys.platform != "darwin":
        print("mac_preflight=skipped_non_darwin")
        return 0

    in_gh_ci = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    rust_status = "skipped_ci"
    if not in_gh_ci:
        found_rust = [b for b in FORBIDDEN_MAC_RUST_BINS if shutil.which(b) is not None]
        if found_rust:
            print(
                f"ERROR (ADR-0100): Local Rust tools found on macOS ({', '.join(found_rust)}). "
                f"Remove local Rust from floor-mac and offload Rust work via ${HOST_ENV_VAR}.",
                file=sys.stderr,
            )
            return 1
        rust_status = "none"

    home_dir = home or Path.home()
    env_apple_root = os.environ.get(APPLE_DEV_ROOT_ENV_VAR, "").strip()
    ext_root = apple_dev_root if apple_dev_root is not None else (Path(env_apple_root) if env_apple_root else None)
    data_vol = Path("/System/Volumes/Data") if Path("/System/Volumes/Data").exists() else Path("/")

    before_internal = free_gib(data_vol)
    before_ext = free_gib(ext_root) if ext_root and ext_root.exists() else None
    needs_cleanup = before_internal < min_free_gib or (before_ext is not None and before_ext < min_free_gib)
    pruned = 0
    if needs_cleanup:
        pruned = cleanup_mac_stale_artifacts(home=home_dir, apple_dev_root=ext_root, max_age_hours=max_age_hours)

    after_internal = free_gib(data_vol)
    after_ext = free_gib(ext_root) if ext_root and ext_root.exists() else None
    ext_msg = f" ext_free_gib={after_ext:.2f}" if after_ext is not None else ""
    print(
        f"mac_preflight=ok rust={rust_status} internal_free_gib={after_internal:.2f}"
        f" (before={before_internal:.2f}, pruned={pruned}, max_age_h={max_age_hours:g}){ext_msg}"
    )
    if after_internal < critical_free_gib:
        print(
            f"ERROR (ADR-0100): Internal macOS disk free space {after_internal:.2f} GiB "
            f"is still below critical threshold {critical_free_gib:.2f} GiB after pruning >{max_age_hours:g}h artifacts.",
            file=sys.stderr,
        )
        return 1
    return 0


def resolve_repo_metadata(start_dir: Path) -> tuple[Path, str, str]:
    top = run_cmd(["git", "rev-parse", "--show-toplevel"], cwd=start_dir)
    if top.returncode != 0:
        raise RuntimeError(f"Not inside a git repository: {start_dir}")
    repo_root = Path(top.stdout.strip())
    remote = run_cmd(["git", "remote", "get-url", "origin"], cwd=repo_root)
    origin_url = remote.stdout.strip() if remote.returncode == 0 else ""
    raw_name = origin_url.rstrip("/").rsplit("/", 1)[-1] if origin_url else repo_root.name
    repo_name = raw_name.removesuffix(".git")
    return repo_root, repo_name, origin_url


def _head_has_path(repo_root: Path, raw_path: bytes) -> bool:
    return run_cmd_bytes(["git", "cat-file", "-e", os.fsdecode(b"HEAD:" + raw_path)], cwd=repo_root).returncode == 0


def _sha256_file(path_bytes: bytes) -> str:
    h = hashlib.sha256()
    with open(path_bytes, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_entry(repo_root: Path, raw_path: bytes) -> list[object]:
    full = os.path.join(os.fsencode(repo_root), raw_path)
    if os.path.islink(full):
        return ["l", 0, hashlib.sha256(os.readlink(full)).hexdigest()]
    st = os.lstat(full)
    exec_bit = 1 if (st.st_mode & 0o111) else 0
    return ["f", exec_bit, _sha256_file(full)]


POST_SYNC_VERIFY_PY = r"""
import base64, hashlib, json, os, subprocess, sys

def sha256_file(path_bytes):
    h = hashlib.sha256()
    with open(path_bytes, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def head_has_path(raw_path):
    res = subprocess.run(["git", "cat-file", "-e", os.fsdecode(b"HEAD:" + raw_path)], capture_output=True)
    return res.returncode == 0

def is_warm_cache(raw_path, excludes):
    return any(part in excludes for part in raw_path.split(b"/"))

manifest = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
errors = []

remote_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if remote_head != manifest["head"]:
    errors.append(f"HEAD mismatch: expected {manifest['head']}, got {remote_head}")

expected_changed = {base64.b64decode(k): v for k, v in manifest["changed"].items()}
expected_deleted = {base64.b64decode(k) for k in manifest["deleted"]}
excludes = {e.encode("utf-8") for e in manifest.get("warm_cache_excludes", [])}

for raw_path, spec in sorted(expected_changed.items()):
    kind, exec_bit, digest = spec
    if not os.path.lexists(raw_path):
        errors.append(f"missing synced path: {os.fsdecode(raw_path)}")
        continue
    if kind == "l":
        if not os.path.islink(raw_path):
            errors.append(f"expected symlink at {os.fsdecode(raw_path)}")
            continue
        actual = hashlib.sha256(os.readlink(raw_path)).hexdigest()
        if actual != digest:
            errors.append(f"symlink target mismatch at {os.fsdecode(raw_path)}")
    else:
        if os.path.islink(raw_path) or not os.path.isfile(raw_path):
            errors.append(f"expected regular file at {os.fsdecode(raw_path)}")
            continue
        st = os.lstat(raw_path)
        actual_exec = 1 if (st.st_mode & 0o111) else 0
        if actual_exec != exec_bit:
            errors.append(f"exec bit mismatch at {os.fsdecode(raw_path)}: expected {exec_bit}, got {actual_exec}")
        actual = sha256_file(raw_path)
        if actual != digest:
            errors.append(f"sha256 mismatch at {os.fsdecode(raw_path)}: expected {digest}, got {actual}")

for raw_path in sorted(expected_deleted):
    prefix = raw_path + b"/"
    replaced_by_dir = any(c.startswith(prefix) for c in expected_changed)
    if replaced_by_dir:
        if os.path.islink(raw_path) or not os.path.isdir(raw_path):
            errors.append(f"expected directory replacing deleted file at {os.fsdecode(raw_path)}")
    elif os.path.lexists(raw_path):
        errors.append(f"deleted path still exists on remote: {os.fsdecode(raw_path)}")

status_res = subprocess.run(
    ["git", "status", "--porcelain", "-z", "--untracked-files=all"],
    capture_output=True,
    check=True,
)
entries = status_res.stdout.split(b"\0")
remote_changed = set()
remote_untracked = set()
remote_deleted = set()
idx = 0
while idx < len(entries):
    item = entries[idx]
    idx += 1
    if len(item) < 4:
        continue
    st = item[:2]
    raw_path = item[3:]
    if (b"R" in st or b"C" in st) and idx < len(entries):
        old_path = entries[idx]
        idx += 1
        if b"R" in st and old_path and head_has_path(old_path):
            remote_deleted.add(old_path)
    exists = os.path.lexists(raw_path)
    is_dir = os.path.isdir(raw_path) and not os.path.islink(raw_path)
    if b"D" in st and (not exists or is_dir):
        if head_has_path(raw_path):
            remote_deleted.add(raw_path)
    elif is_dir:
        if head_has_path(raw_path):
            remote_deleted.add(raw_path)
    elif exists:
        remote_changed.add(raw_path)
        if st == b"??":
            remote_untracked.add(raw_path)

expected_changed_keys = set(expected_changed.keys())
extra_changed = {
    p for p in (remote_changed - expected_changed_keys)
    if not (p in remote_untracked and is_warm_cache(p, excludes))
}
missing_changed = expected_changed_keys - remote_changed
if extra_changed:
    errors.append("unexpected extra remote dirty paths: " + ", ".join(os.fsdecode(p) for p in sorted(extra_changed)[:10]))
if missing_changed:
    errors.append("expected dirty paths clean/missing on remote: " + ", ".join(os.fsdecode(p) for p in sorted(missing_changed)[:10]))
if remote_deleted != expected_deleted:
    extra_del = remote_deleted - expected_deleted
    missing_del = expected_deleted - remote_deleted
    if extra_del:
        errors.append("unexpected remote deleted paths: " + ", ".join(os.fsdecode(p) for p in sorted(extra_del)[:10]))
    if missing_del:
        errors.append("expected deleted paths not deleted on remote: " + ", ".join(os.fsdecode(p) for p in sorted(missing_del)[:10]))

if errors:
    for err in errors:
        sys.stderr.write(f"ERROR (ADR-0100 post-sync): {err}\n")
    sys.exit(1)
""".strip()


def collect_dirty_paths(repo_root: Path) -> tuple[list[bytes], list[bytes]]:
    res = run_cmd_bytes(["git", "status", "--porcelain", "-z", "--untracked-files=all"], cwd=repo_root)
    if res.returncode != 0:
        raise RuntimeError(f"git status failed: {res.stderr.decode('utf-8', 'replace').strip()}")
    entries = res.stdout.split(b"\0")
    changed: list[bytes] = []
    deleted: list[bytes] = []
    idx = 0
    while idx < len(entries):
        item = entries[idx]
        idx += 1
        if len(item) < 4:
            continue
        status = item[:2]
        raw_path = item[3:]
        if (b"R" in status or b"C" in status) and idx < len(entries):
            old_path = entries[idx]
            idx += 1
            if b"R" in status and old_path and _head_has_path(repo_root, old_path):
                deleted.append(old_path)
        full = repo_root / os.fsdecode(raw_path)
        if b"D" in status and (not full.exists() or full.is_dir()):
            if _head_has_path(repo_root, raw_path):
                deleted.append(raw_path)
        elif full.is_dir() and not full.is_symlink():
            if _head_has_path(repo_root, raw_path):
                deleted.append(raw_path)
        elif full.exists() or full.is_symlink():
            changed.append(raw_path)
    return sorted(set(changed)), sorted(set(deleted))


def build_sync_manifest(repo_root: Path, head_sha: str, changed: list[bytes], deleted: list[bytes]) -> dict[str, object]:
    return {
        "head": head_sha,
        "changed": {
            base64.b64encode(raw).decode("ascii"): _fingerprint_entry(repo_root, raw)
            for raw in changed
        },
        "deleted": [base64.b64encode(raw).decode("ascii") for raw in deleted],
        "warm_cache_excludes": list(WARM_CACHE_EXCLUDES),
    }


def stage_sync_payload(repo_root: Path, stage_dir: Path) -> tuple[str, bool, bool, bool]:
    head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root, check=True).stdout.strip()
    has_bundle = False
    base_ref = None
    for candidate in ("origin/main", "origin/HEAD"):
        mb = run_cmd(["git", "merge-base", candidate, "HEAD"], cwd=repo_root)
        if mb.returncode == 0 and mb.stdout.strip():
            base_ref = mb.stdout.strip()
            break
    if base_ref and base_ref != head:
        bundle_path = stage_dir / "delta.bundle"
        b = run_cmd(["git", "bundle", "create", str(bundle_path), f"{base_ref}..HEAD"], cwd=repo_root)
        has_bundle = b.returncode == 0 and bundle_path.is_file()
    elif not base_ref:
        bundle_path = stage_dir / "delta.bundle"
        b = run_cmd(["git", "bundle", "create", str(bundle_path), "HEAD"], cwd=repo_root)
        has_bundle = b.returncode == 0 and bundle_path.is_file()

    changed, deleted = collect_dirty_paths(repo_root)
    has_delta = False
    if changed:
        tar_path = stage_dir / "delta.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for raw_rel in changed:
                rel = os.fsdecode(raw_rel)
                tf.add(repo_root / rel, arcname=rel, recursive=False)
        has_delta = True
    has_deleted = False
    if deleted:
        (stage_dir / "deleted.z").write_bytes(b"\0".join(deleted) + b"\0")
        has_deleted = True
    manifest = build_sync_manifest(repo_root, head, changed, deleted)
    (stage_dir / "sync_manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return head, has_bundle, has_delta, has_deleted


def build_remote_script(
    cfg: OffloadConfig,
    remote_tmp: str,
    head_sha: str,
    has_bundle: bool,
    has_delta: bool,
    has_deleted: bool,
) -> str:
    clean_flags = " ".join(f"-e {shlex.quote(ex)}" for ex in WARM_CACHE_EXCLUDES)
    cmd_str = " ".join(shlex.quote(arg) for arg in cfg.command)
    lines = [
        "set -eu",
        "umask 077",
        'export PATH="$HOME/.cache/unpolar-offload/.bin:$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:$PATH"',
        f"REMOTE_TMP={shlex.quote(remote_tmp)}",
        f"REPO_NAME={shlex.quote(cfg.repo_name)}",
        f"REPOS_ROOT={shlex.quote(cfg.remote_repos_root)}",
        f"ORIGIN_URL={shlex.quote(cfg.origin_url)}",
        f"HEAD_SHA={shlex.quote(head_sha)}",
        'case "$REPOS_ROOT" in',
        '  "~") RESOLVED_REPOS_ROOT="$HOME" ;;',
        "  '~/'*) RESOLVED_REPOS_ROOT=\"$HOME/${REPOS_ROOT#'~/'}\" ;;",
        '  \'$HOME\') RESOLVED_REPOS_ROOT="$HOME" ;;',
        "  '$HOME/'*) RESOLVED_REPOS_ROOT=\"$HOME/${REPOS_ROOT#'$HOME/'}\" ;;",
        '  *) RESOLVED_REPOS_ROOT="$REPOS_ROOT" ;;',
        "esac",
        'mkdir -p -m 700 "$HOME/.cache/unpolar-offload/.bin" "$REMOTE_TMP"',
        'if ! python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" 2>/dev/null; then',
        "  for py in python3.13 python3.12; do",
        '    PY_BIN="$(command -v "$py" 2>/dev/null || true)"',
        '    if [ -n "$PY_BIN" ]; then ln -sf "$PY_BIN" "$HOME/.cache/unpolar-offload/.bin/python3"; export PATH="$HOME/.cache/unpolar-offload/.bin:$PATH"; break; fi',
        "  done",
        "fi",
        'WORKDIR="$HOME/.cache/unpolar-offload/$REPO_NAME"',
        'LOCKFILE="$HOME/.cache/unpolar-offload/$REPO_NAME.lock"',
        'exec 9>"$LOCKFILE"',
        "flock 9",
    ]
    if cfg.sync:
        lines.extend([
            'if [ ! -d "$WORKDIR/.git" ]; then',
            '  SEED="$RESOLVED_REPOS_ROOT/$REPO_NAME"',
            '  if [ -d "$SEED/.git" ]; then',
            '    git clone --quiet "$SEED" "$WORKDIR"',
            '    [ -n "$ORIGIN_URL" ] && git -C "$WORKDIR" remote set-url origin "$ORIGIN_URL"',
            "  else",
            '    git clone --quiet "$ORIGIN_URL" "$WORKDIR"',
            "  fi",
            "fi",
            'cd "$WORKDIR"',
            'if ! git cat-file -e "${HEAD_SHA}^{commit}" 2>/dev/null; then',
            "  git fetch --quiet origin || true",
            "fi",
        ])
        if has_bundle:
            lines.append('git fetch --force "$REMOTE_TMP/delta.bundle" "+HEAD:refs/offload/head"')
            lines.append("git checkout --quiet --force refs/offload/head")
        else:
            lines.append('git checkout --quiet --force "$HEAD_SHA"')
        lines.append(f"git clean -ffdx -q {clean_flags}")
        if has_deleted:
            lines.append(
                'python3 -c \'import os,shutil,sys\n'
                'for raw in open(sys.argv[1], "rb").read().split(b"\\0"):\n'
                '    if not raw: continue\n'
                '    p = os.fsdecode(raw)\n'
                '    if os.path.islink(p) or os.path.isfile(p): os.unlink(p)\n'
                '    elif os.path.isdir(p): shutil.rmtree(p)\n'
                '\' "$REMOTE_TMP/deleted.z"'
            )
        if has_delta:
            lines.append('tar -xzf "$REMOTE_TMP/delta.tar.gz" -C "$WORKDIR"')
        lines.extend([
            'if ! python3 - "$REMOTE_TMP/sync_manifest.json" >"$REMOTE_TMP/output.log" 2>&1 <<\'__UNPOLAR_POST_SYNC_EOF__\'',
            POST_SYNC_VERIFY_PY,
            "__UNPOLAR_POST_SYNC_EOF__",
            "then",
            '  printf "1\\n" > "$REMOTE_TMP/exit_code"',
            "  exit 1",
            "fi",
        ])
    else:
        lines.extend([
            'TARGET="$RESOLVED_REPOS_ROOT/$REPO_NAME"',
            '[ -d "$TARGET" ] || TARGET="$WORKDIR"',
            'cd "$TARGET"',
        ])
    lines.extend([
        "set +e",
        f"({cmd_str}) >\"$REMOTE_TMP/output.log\" 2>&1",
        "RC=$?",
        "set -e",
        'printf "%s\\n" "$RC" > "$REMOTE_TMP/exit_code"',
        'exit "$RC"',
    ])
    return "\n".join(lines) + "\n"


def pick_or_create_session(host: str) -> tuple[str, bool]:
    ls_res = run_cmd(["rex", "-S", host, "ls", "--json"])
    if ls_res.returncode == 0 and ls_res.stdout.strip():
        sessions = json.loads(ls_res.stdout).get("sessions", [])
        for sess in sessions:
            label = str(sess.get("label", ""))
            if not label.startswith(OWNED_SESSION_PREFIX):
                return str(sess["session_id"]), False
    unique_label = f"{OWNED_SESSION_PREFIX}{uuid.uuid4().hex[:10]}"
    new_res = run_cmd(["rex", "-S", host, "new", unique_label, "--json"])
    if new_res.returncode != 0:
        raise RuntimeError(f"Failed to create Rex session on {host}: {new_res.stderr.strip()}")
    return str(json.loads(new_res.stdout)["session_id"]), True


def run_remote_script(
    host: str,
    script: str,
    label: str = "rex-offload",
    session_id: str | None = None,
) -> tuple[int, str]:
    owned_session = False
    active_session = session_id
    if not active_session:
        active_session, owned_session = pick_or_create_session(host)
    window_id = ""
    block_id = ""
    try:
        res = run_cmd([
            "rex", "-S", host, "run", "-s", active_session,
            "--label", label, "--keep-open", "--focus=false", "--json", "--wait",
            "--", "sh", "-c", script,
        ])
        meta = json.loads(res.stdout) if res.stdout.strip() else {}
        window_id = str(meta.get("window_id", ""))
        block_ids = meta.get("block_ids") or []
        block_id = str(block_ids[0]) if block_ids else ""
        captured = ""
        if block_id:
            cap = run_cmd(["rex", "-S", host, "capture", "-b", block_id, "--trim"])
            if cap.returncode == 0:
                captured = cap.stdout
        return res.returncode, captured
    finally:
        if window_id:
            run_cmd(["rex", "-S", host, "window", "close", "-s", active_session, window_id])
        if owned_session and active_session:
            run_cmd(["rex", "-S", host, "kill", active_session])


def check_remote_host(host: str) -> int:
    who = run_cmd(["rex", "-S", host, "whoami", "--json"])
    if who.returncode != 0:
        print(f"ERROR: Rex host '{host}' unreachable: {who.stderr.strip()}", file=sys.stderr)
        return 1
    probe = [
        "set -u",
        'export PATH="$HOME/.cache/unpolar-offload/.bin:$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:$PATH"',
        'OS_NAME="$(uname -s)"',
        'echo "os=$(uname -srm)"',
        "RC=0",
        '[ "$OS_NAME" = "Linux" ] || { echo "ERROR: expected Linux host, got $OS_NAME"; RC=1; }',
        "for t in " + " ".join(PREFLIGHT_TOOLS) + "; do",
        '  BIN="$(command -v "$t" 2>/dev/null || true)"',
        '  if [ -n "$BIN" ]; then printf "%s=%s\\n" "$t" "$BIN"; else printf "%s=missing\\n" "$t"; RC=1; fi',
        "done",
        'exit "$RC"',
    ]
    rc, output = run_remote_script(host, "\n".join(probe), label="rex-offload-check")
    print(f"rex_host={host}")
    print(output.rstrip())
    return 0 if rc == 0 else (rc if rc != 0 else 1)


def execute_offload(cfg: OffloadConfig) -> int:
    who = run_cmd(["rex", "-S", cfg.host, "whoami", "--json"])
    if who.returncode != 0:
        print(f"ERROR: Rex host '{cfg.host}' unreachable: {who.stderr.strip()}", file=sys.stderr)
        return 1

    run_id = uuid.uuid4().hex[:12]
    remote_tmp = f"/tmp/unpolar-offload-{run_id}"
    session_id, created_session = pick_or_create_session(cfg.host)
    remote_dir_created = False
    with tempfile.TemporaryDirectory(prefix="rex-offload-") as tmp_str:
        stage_dir = Path(tmp_str)
        try:
            mk = run_remote_script(
                cfg.host,
                f"umask 077 && mkdir -p -m 700 {shlex.quote(remote_tmp)}",
                label="rex-offload-mkdir",
                session_id=session_id,
            )
            if mk[0] != 0:
                print(f"ERROR: remote staging mkdir failed on {cfg.host}", file=sys.stderr)
                return 1
            remote_dir_created = True

            head_sha, has_bundle, has_delta, has_deleted = ("", False, False, False)
            if cfg.sync:
                head_sha, has_bundle, has_delta, has_deleted = stage_sync_payload(cfg.repo_root, stage_dir)
                for fname, present in (
                    ("delta.bundle", has_bundle),
                    ("delta.tar.gz", has_delta),
                    ("deleted.z", has_deleted),
                    ("sync_manifest.json", True),
                ):
                    if present:
                        os.chmod(stage_dir / fname, 0o600)
                        cp = run_cmd([
                            "rex", "cp", "-s", session_id,
                            str(stage_dir / fname), f"{cfg.host}:{remote_tmp}/{fname}",
                        ])
                        if cp.returncode != 0:
                            print(f"ERROR: rex cp {fname} failed: {cp.stderr.strip()}", file=sys.stderr)
                            return 1

            script = build_remote_script(cfg, remote_tmp, head_sha, has_bundle, has_delta, has_deleted)
            rc, captured = run_remote_script(cfg.host, script, session_id=session_id)
            local_log = stage_dir / "output.log"
            cp_log = run_cmd([
                "rex", "cp", "-s", session_id,
                f"{cfg.host}:{remote_tmp}/output.log", str(local_log),
            ])
            if cp_log.returncode != 0 or not local_log.is_file():
                if captured.strip():
                    sys.stderr.write(captured.rstrip() + "\n")
                print(
                    f"ERROR: failed to retrieve remote output log from {cfg.host}:{remote_tmp}/output.log: "
                    f"{cp_log.stderr.strip()}",
                    file=sys.stderr,
                )
                return 1
            sys.stdout.buffer.write(local_log.read_bytes())
            sys.stdout.buffer.flush()
            local_rc = stage_dir / "exit_code"
            cp_rc = run_cmd([
                "rex", "cp", "-s", session_id,
                f"{cfg.host}:{remote_tmp}/exit_code", str(local_rc),
            ])
            if cp_rc.returncode == 0 and local_rc.is_file():
                raw_rc = local_rc.read_text(encoding="utf-8").strip()
                if raw_rc.isdigit():
                    return int(raw_rc)
            return rc
        finally:
            if remote_dir_created:
                run_remote_script(
                    cfg.host,
                    f"rm -rf {shlex.quote(remote_tmp)}",
                    label="rex-offload-cleanup",
                    session_id=session_id,
                )
            if created_session and session_id:
                run_cmd(["rex", "-S", cfg.host, "kill", session_id])


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offload Rust and Linux-testable commands to linux-opt-host over Rex.")
    parser.add_argument("--host", default=os.environ.get(HOST_ENV_VAR, "").strip(), help=f"Rex host label (default: ${HOST_ENV_VAR}).")
    parser.add_argument("--repo-dir", default=".", help="Local repository directory (default: current directory).")
    parser.add_argument("--remote-repos-root", default=os.environ.get(REPOS_ROOT_ENV_VAR, "$HOME/repos"), help="Remote repos root seed directory.")
    parser.add_argument("--no-sync", action="store_true", help="Run directly in existing remote checkout without syncing local changes.")
    parser.add_argument("--force-remote", action="store_true", help="Force Rex offload even when already running on Linux.")
    parser.add_argument("--check", action="store_true", help="Check Rex host reachability and remote Linux toolchain.")
    parser.add_argument("--cmd-env", default="", help="Read shell command verbatim from the named environment variable (avoids Makefile quoting loss).")
    parser.add_argument("--mac-preflight", action="store_true", help="Verify macOS has no local Rust and sufficient disk space (auto-pruning >12h artifacts if low).")
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=float(os.environ.get(MIN_FREE_GIB_ENV_VAR, DEFAULT_MIN_FREE_GIB)),
        help=f"Minimum free GiB on macOS before auto-pruning stale artifacts (default: {DEFAULT_MIN_FREE_GIB:g}).",
    )
    parser.add_argument("--critical-free-gib", type=float, default=DEFAULT_CRITICAL_FREE_GIB, help="Hard fail GiB floor after cleanup.")
    parser.add_argument("--max-age-hours", type=float, default=DEFAULT_MAX_AGE_HOURS, help="Prune stale Mac artifacts older than this many hours.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (prefix with --).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(sys.argv[1:] if argv is None else argv)
    if ns.mac_preflight:
        return run_mac_preflight(
            min_free_gib=ns.min_free_gib,
            critical_free_gib=ns.critical_free_gib,
            max_age_hours=ns.max_age_hours,
        )

    if ns.cmd_env:
        raw_cmd = os.environ.get(ns.cmd_env, "").strip()
        if not raw_cmd:
            print(f"ERROR: Environment variable {ns.cmd_env} is empty.", file=sys.stderr)
            return 2
        cmd = ["sh", "-c", raw_cmd]
    else:
        cmd = [arg for i, arg in enumerate(ns.command) if not (i == 0 and arg == "--")]

    if ns.check:
        if sys.platform.startswith("linux") and not ns.force_remote:
            print("rex_host=local-linux")
            return 0
        if not ns.host:
            print(f"ERROR: Set {HOST_ENV_VAR} (outside git) or pass --host <rex-host>.", file=sys.stderr)
            return 2
        return check_remote_host(ns.host)

    if not cmd:
        print("ERROR: No command provided. Pass -- <command...> or --cmd-env <VAR>.", file=sys.stderr)
        return 2

    repo_root, repo_name, origin_url = resolve_repo_metadata(Path(ns.repo_dir).resolve())
    if sys.platform.startswith("linux") and not ns.force_remote:
        proc = subprocess.run(cmd, cwd=repo_root, check=False)
        return proc.returncode

    if not ns.host:
        print(f"ERROR: Set {HOST_ENV_VAR} (outside git) or pass --host <rex-host>.", file=sys.stderr)
        return 2

    cfg = OffloadConfig(
        host=ns.host,
        repo_root=repo_root,
        repo_name=repo_name,
        origin_url=origin_url,
        remote_repos_root=ns.remote_repos_root,
        sync=not ns.no_sync,
        command=tuple(cmd),
    )
    return execute_offload(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
