"""Manage a local llama.cpp server: download the binary + model into .runtime/, start, reuse, stop."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from t2l.config import Settings
from t2l.llm import LLMError, get_json

if os.name == "nt":
    import msvcrt
else:
    import fcntl

T = TypeVar("T")
UA = {"User-Agent": "text-to-item-list"}
QUANT_PREFERENCE = ("Q4_K_M", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0")
MMPROJ_PREFERENCE = ("Q8_0", "F16", "BF16", "F32")


def _log(msg: str) -> None:
    print(f"[t2l] {msg}", file=sys.stderr, flush=True)


class LocalRuntime:
    """Thread-safe manager. `status` / `detail` are for the UI."""

    def __init__(self, settings: Settings, verbose: bool = True):
        self.s = settings
        self.verbose = verbose
        self.dir = settings.runtime_dir
        self.state_file = self.dir / "server.json"
        self.log_file = self.dir / "llama-server.log"
        self._lock = threading.RLock()
        self.status = "external" if settings.local_url else "stopped"
        self.detail = settings.local_url or ""
        self.error = ""
        self.started_here = False
        self._proc: subprocess.Popen | None = None
        self._stops = 0  # how often stop() was called: starts asked for before the last one give up
        self._start_asked_at = 0  # value of _stops when the start that holds the lock was asked for
        self._mmproj_loaded: bool | None = None

    # ------------------------------------------------------------ status helpers

    def _set(self, status: str, detail: str = "") -> None:
        self.status, self.detail = status, detail
        if self.verbose and detail:
            _log(detail)

    def info(self) -> dict:
        st = self._read_state()
        if not self.s.local_url and self.status in ("ready", "stopped"):
            # Another process (CLI, another UI) may have started or stopped the shared server.
            ours = st and st.get("model_key") == self._model_key()
            alive = bool(ours) and self._health(st["url"], timeout=0.5) == 200
            if alive and self.status == "stopped":
                self.status, self.detail = "ready", f"Local model ready: {self.model_label()}"
            elif not alive and self.status == "ready":
                self.status, self.detail = "stopped", ""
        return {
            "status": self.status,
            "detail": self.detail,
            "error": self.error,
            "model": self.model_label(),
            "url": self.s.local_url or (st or {}).get("url", ""),
            "vision": self.supports_vision(),
        }

    def model_label(self) -> str:
        m = self.s.local_model
        return Path(m).name if m.lower().endswith(".gguf") else m

    def supports_vision(self) -> bool:
        if self.s.local_url:
            return True  # can't know; let the server decide
        if self._mmproj_loaded is not None:
            return self._mmproj_loaded
        st = self._read_state()
        if st and st.get("model_key") == self._model_key():
            return bool(st.get("mmproj"))
        return self.s.local_vision

    def _model_key(self) -> str:
        return (f"{self.s.local_model}|vision={self.s.local_vision}|ctx={self.s.local_ctx}|{self.s.local_mmproj}"
                f"|{self.s.llama_bin or self._asset_name()}")

    # ------------------------------------------------------------ state file

    def _read_state(self) -> dict | None:
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_state(self, st: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(st, indent=2), encoding="utf-8")

    @staticmethod
    def _health(url: str, timeout: float = 2) -> int | None:
        """HTTP status of /health (200 ready, 503 loading) or None if nothing listens."""
        try:
            with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code
        except (urllib.error.URLError, OSError):
            return None

    @staticmethod
    def _is_llama(url: str) -> bool:
        """Whether a llama.cpp server answers there, and not some other program that got the same port."""
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as r:
                return json.loads(r.read(1000)).get("status") == "ok"
        except urllib.error.HTTPError as e:
            return e.code == 503 and b"Loading model" in e.read(1000)
        except (OSError, ValueError, AttributeError):
            return False

    @contextmanager
    def _only_one_start(self) -> Iterator[None]:
        """Let one process at a time download and start things in this folder: the web UI and a CLI call may both
        want to. The system releases the lock even if the process dies. Folders on some network drives can't be
        locked; there it goes ahead without."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "start.lock", "a+b") as f:
            waiting = False
            while (locked := _try_lock(f)) is False:
                if not waiting:
                    waiting = True
                    self._set("starting", "Waiting for another t2l that is preparing the local model...")
                self._check_cancelled()
                time.sleep(0.3)
            try:
                yield
            finally:
                if locked:
                    _unlock(f)

    # ------------------------------------------------------------ public API

    def ensure_running(self, asked_at: int | None = None) -> str:
        """Return the base URL of a ready server, downloading/starting as needed (blocking)."""
        if self.s.local_url:
            return self.s.local_url
        if asked_at is None:
            asked_at = self._stops
        with self._lock:
            self._start_asked_at = asked_at
            self._check_cancelled()  # stopped while this was waiting for its turn
            if url := self._running_url():
                return url
            try:
                with self._only_one_start():
                    if url := self._running_url():  # started by the process we waited for
                        return url
                    st = self._read_state()
                    if st and st.get("model_key") == self._model_key() and self._health(st["url"]) == 503:
                        self._mmproj_loaded = bool(st.get("mmproj"))
                        self._wait_ready(st["url"], None)
                        return st["url"]
                    if st:  # stale or different model
                        self._stop_state(st)
                    return self._start()
            except Exception as e:
                if self._stops != asked_at:
                    self._set("stopped", "Local model stopped.")
                else:
                    self.error = str(e)
                    self._set("error", f"Local model failed: {e}")
                raise

    def with_server(self, use: Callable[[str], T]) -> T:
        """use(base URL), and once more if the server went away meanwhile: a CLI call stops the one it started when
        it is done, even if others are using it."""
        asked_at = self._stops
        url = self.ensure_running(asked_at)
        try:
            return use(url)
        except LLMError:
            if self.s.local_url or self._health(url) is not None:
                raise
            return use(self.ensure_running(asked_at))

    def _running_url(self) -> str | None:
        st = self._read_state()
        if not st or st.get("model_key") != self._model_key() or self._health(st["url"]) != 200:
            return None
        self._mmproj_loaded = bool(st.get("mmproj"))
        self.error = ""
        self._set("ready", f"Local model ready: {self.model_label()}")
        return st["url"]

    def start_async(self) -> None:
        if self.s.local_url or self.status in ("downloading", "starting"):
            return
        threading.Thread(target=self._safe_start, args=(self._stops,), daemon=True).start()

    def _safe_start(self, asked_at: int) -> None:
        try:
            self.ensure_running(asked_at)
        except Exception:  # noqa: BLE001  (already recorded in self.error)
            pass

    def prepare(self) -> tuple[list[str], Path, Path | None]:
        """Download what is missing, without starting anything: (command, model, mmproj)."""
        with self._lock, self._only_one_start():
            return self.server_command(), *self.resolve_model()

    def stop(self) -> bool:
        self._stops += 1
        if not self._lock.acquire(timeout=5):
            # A download that is stuck on the network gives up as soon as it gets to look at _stops.
            self._set("stopped", "Local model stopped.")
            return True
        try:
            self.error = ""
            st = self._read_state()
            if not st:
                self._set("stopped", "")
                return False
            self._stop_state(st)
            self._set("stopped", "Local model stopped.")
            return True
        finally:
            self._lock.release()

    def stop_if_started_here(self) -> None:
        """Only the server that this object started: another process may have replaced it with its own since."""
        proc = self._proc
        if not self.started_here or not proc:
            return
        self._stops += 1
        self._stop_state({"pid": proc.pid})
        self._set("stopped", "Local model stopped.")

    def _check_cancelled(self) -> None:
        if self._stops != self._start_asked_at:
            raise LLMError("The local model was stopped.")

    # ------------------------------------------------------------ start / stop

    def _stop_state(self, st: dict) -> None:
        pid = st.get("pid")
        proc, self._proc = self._proc, None
        if proc and proc.pid == pid:  # started by this object, so there is no doubt about whose process it is
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        # Otherwise only kill if llama.cpp still answers on the recorded port (guards against PID reuse).
        elif pid and self._is_llama(st.get("url", "")):
            try:
                os.kill(int(pid), signal.SIGTERM)
            except (OSError, ValueError):
                pass
            for _ in range(50):
                if self._health(st["url"], timeout=0.5) is None:
                    break
                time.sleep(0.1)
            else:
                raise LLMError(f"Could not stop the llama.cpp server at {st['url']} (process {pid}).")
        if (self._read_state() or {}).get("pid") == pid:
            self.state_file.unlink(missing_ok=True)
        self.started_here = False

    def _start(self) -> str:
        cmd_prefix = self.server_command()
        model, mmproj = self.resolve_model()
        self._check_cancelled()
        port = self.s.local_port or _free_port()
        url = f"http://127.0.0.1:{port}"
        cmd = [*cmd_prefix, "-m", str(model)]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
        cmd += [
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", str(self.s.local_gpu_layers), "-c", str(self.s.local_ctx),
            "--jinja", "--no-webui", "-np", "1", "--reasoning", "off",
        ]
        if self.s.local_sleep_idle > 0:
            cmd += ["--sleep-idle-seconds", str(self.s.local_sleep_idle)]
        if self.s.local_extra_args:
            cmd += shlex.split(self.s.local_extra_args, posix=os.name != "nt")

        self._set("starting", f"Starting llama.cpp with {Path(model).name} on port {port}...")
        self.dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_file, "wb")
        kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
                        "cwd": str(Path(cmd_prefix[0]).parent)}
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:  # survive the parent (CLI reuse); breakaway can be refused inside some job objects
                proc = subprocess.Popen(cmd, creationflags=flags | 0x01000000, **kwargs)  # CREATE_BREAKAWAY_FROM_JOB
            except OSError:
                proc = subprocess.Popen(cmd, creationflags=flags, **kwargs)
        else:
            proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
        log.close()
        self._proc = proc

        st = {"pid": proc.pid, "url": url, "model_key": self._model_key(),
              "model": str(model), "mmproj": str(mmproj) if mmproj else "", "cmd": cmd}
        self.started_here = True
        self._mmproj_loaded = bool(mmproj)
        try:
            self._write_state(st)
            self._wait_ready(url, proc)
        except BaseException:  # too slow, cancelled or Ctrl+C: don't leave it running
            self._stop_state(st)
            raise
        return url

    def _wait_ready(self, url: str, proc: subprocess.Popen | None) -> None:
        deadline = time.time() + self.s.local_start_timeout
        self._set("starting", f"Loading {self.model_label()} into memory...")
        while time.time() < deadline:
            self._check_cancelled()
            if proc is not None and proc.poll() is not None:
                tail = self.log_tail(15)
                try:
                    self.state_file.unlink()
                except OSError:
                    pass
                raise LLMError(f"llama-server exited with code {proc.returncode}.\n{tail}")
            if self._health(url) == 200:
                self._check_cancelled()
                self.error = ""
                self._set("ready", f"Local model ready: {self.model_label()}")
                return
            time.sleep(0.4)
        raise LLMError(f"llama-server did not become ready within {self.s.local_start_timeout}s.\n{self.log_tail(10)}")

    def log_tail(self, n: int = 20) -> str:
        try:
            lines = self.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return ""

    # ------------------------------------------------------------ binary

    def server_command(self) -> list[str]:
        if self.s.llama_bin:
            p = Path(self.s.llama_bin)
            if p.is_dir():
                p = _find_exe(p, "llama-server") or p
            exe = shutil.which(str(p)) or (str(p) if p.exists() else None)
            exe = exe and str(Path(exe).absolute())  # it is started from another folder
            if not exe:
                raise LLMError(f"LLAMA_SERVER_BIN not found: {self.s.llama_bin}")
            # The unified `llama` CLI needs the `serve` subcommand.
            return [exe, "serve"] if Path(exe).stem.lower() == "llama" else [exe]
        bin_dir = self.dir / "llama.cpp" / self._asset_name().removesuffix(".zip").removesuffix(".tar.gz")
        exe = _find_exe(bin_dir, "llama-server")
        if not exe:
            self._download_llama(bin_dir)
            exe = _find_exe(bin_dir, "llama-server")
            if not exe:
                raise LLMError(f"llama-server not found after extracting into {bin_dir}")
        return [str(exe)]

    def _asset_name(self) -> str:
        b, v = self.s.llama_build, self.s.llama_variant
        sysname, machine = platform.system(), platform.machine().lower()
        arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
        if sysname == "Windows":
            return f"llama-{b}-bin-win-{v}-{arch}.zip"
        if sysname == "Darwin":
            return f"llama-{b}-bin-macos-{arch}.tar.gz"
        return f"llama-{b}-bin-ubuntu-{'' if v == 'cpu' else v + '-'}{arch}.tar.gz"

    def _download_llama(self, bin_dir: Path) -> None:
        name = self._asset_name()
        api = f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{self.s.llama_build}"
        try:
            rel = get_json(api, UA)
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Cannot fetch llama.cpp release {self.s.llama_build}: {e}") from None
        asset = next((a for a in rel.get("assets", []) if a["name"] == name), None)
        if not asset:
            avail = ", ".join(a["name"] for a in rel.get("assets", []) if "bin" in a["name"])
            raise LLMError(f"Release {self.s.llama_build} has no asset {name}. Available: {avail}")
        tmp = self.dir / "downloads" / name
        self._download(asset["browser_download_url"], tmp, f"llama.cpp {self.s.llama_build}",
                       (asset.get("digest") or "").removeprefix("sha256:"))
        self._set("downloading", f"Extracting {name}...")
        staging = bin_dir.with_name(bin_dir.name + ".partial")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(tmp) as z:
                z.extractall(staging)
        else:
            with tarfile.open(tmp) as t:
                t.extractall(staging, filter="data")
        shutil.rmtree(bin_dir, ignore_errors=True)
        staging.rename(bin_dir)
        tmp.unlink(missing_ok=True)
        if os.name != "nt":
            for f in bin_dir.rglob("llama-*"):
                f.chmod(f.stat().st_mode | 0o111)

    # ------------------------------------------------------------ model

    def resolve_model(self) -> tuple[Path, Path | None]:
        spec = self.s.local_model
        if spec.lower().endswith(".gguf"):
            model = Path(spec).expanduser().absolute()  # llama.cpp is started from another folder
            if not model.is_file():
                raise LLMError(f"LOCAL_MODEL file not found: {spec}")
            mmproj = Path(self.s.local_mmproj).expanduser().absolute() if self.s.local_mmproj and self.s.local_vision else None
            if mmproj and not mmproj.is_file():
                raise LLMError(f"LOCAL_MMPROJ file not found: {mmproj}")
            return model, mmproj

        repo, _, quant = spec.partition(":")
        if not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", repo):
            raise LLMError(f"LOCAL_MODEL should look like user/repo:QUANT or end in .gguf, not {spec!r}.")
        folder = self.dir / "models" / repo.replace("/", "__")
        files = self._repo_files(repo, folder)
        ggufs = [f for f in files if f.lower().endswith(".gguf")]
        weights = [f for f in ggufs if not Path(f).name.lower().startswith(("mmproj", "mtp-", "mtp_"))]
        projs = [f for f in ggufs if Path(f).name.lower().startswith("mmproj")]
        model_file = _pick(weights, (quant,) if quant else QUANT_PREFERENCE)
        if not model_file:
            raise LLMError(f"No GGUF weights matching {quant or 'a default quant'} in {repo}. Files: {', '.join(ggufs)}")
        if "-00001-of-" in model_file:
            raise LLMError(f"{model_file} is split into parts; pick a smaller quant.")
        model = self._fetch_hf(repo, model_file, folder)
        mmproj = None
        if self.s.local_vision and projs:
            mmproj = self._fetch_hf(repo, _pick(projs, MMPROJ_PREFERENCE) or projs[0], folder)
        return model, mmproj

    def _repo_files(self, repo: str, folder: Path) -> list[str]:
        cache = folder / "_files.json"
        if cache.is_file():
            try:
                return json.loads(cache.read_text(encoding="utf-8"))
            except ValueError:
                pass
        try:
            tree = get_json(f"https://huggingface.co/api/models/{repo}/tree/main", UA)
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Cannot list Hugging Face repo {repo}: {e}") from None
        files = [t["path"] for t in tree if t.get("type") == "file"]
        folder.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(files), encoding="utf-8")
        return files

    def _fetch_hf(self, repo: str, file: str, folder: Path) -> Path:
        dest = folder / file
        if dest.is_file():
            return dest
        if not dest.resolve().is_relative_to(folder.resolve()):
            raise LLMError(f"Unexpected file name in {repo}: {file!r}")
        try:  # Hugging Face lists the SHA-256 of large files
            tree = get_json(f"https://huggingface.co/api/models/{repo}/tree/main", UA)
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Cannot list Hugging Face repo {repo}: {e}") from None
        sha256 = next(((t.get("lfs") or {}).get("oid", "") for t in tree if t.get("path") == file), "")
        self._download(f"https://huggingface.co/{repo}/resolve/main/{file}", dest, Path(file).name, sha256)
        return dest

    # ------------------------------------------------------------ download

    def _download(self, url: str, dest: Path, label: str, sha256: str = "") -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(url, headers=UA)
        done = 0
        if part.exists():  # resume
            done = part.stat().st_size
            req.add_header("Range", f"bytes={done}-")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                if done and r.status != 206:
                    done = 0
                rest = int(r.headers.get("Content-Length") or 0)
                full = re.search(r"/(\d+)$", r.headers.get("Content-Range") or "")
                size = int(full[1]) if full else rest + done if rest else 0  # 0: unknown
                last = 0.0
                with open(part, "ab" if done else "wb") as f:
                    while chunk := r.read1(1 << 20):  # whatever has arrived, so that Stop works on slow networks
                        self._check_cancelled()
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 1:
                            last = time.time()
                            pct = f"{done * 100 // size}% " if size else ""
                            self.status = "downloading"
                            self.detail = f"Downloading {label}: {pct}({done / 1e9:.2f} / {size / 1e9:.2f} GB)"
                            if self.verbose:
                                print(f"\r[t2l] {self.detail}   ", end="", file=sys.stderr, flush=True)
            if size and done != size:
                raise OSError(f"got {done} of {size} bytes")
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():
                if not sha256:  # complete or outdated? without a checksum there is no telling, so start over
                    part.unlink()
                    return self._download(url, dest, label)
            else:
                raise LLMError(f"Download failed ({e.code}) for {url}") from None
        except (urllib.error.URLError, OSError) as e:
            raise LLMError(f"Download interrupted for {label}: {e}. Run again to resume.") from None
        if self.verbose:
            print(file=sys.stderr)
        if sha256:
            self._set("downloading", f"Checking {label}...")
            if _sha256(part, self._check_cancelled) != sha256:
                part.unlink(missing_ok=True)
                raise LLMError(f"Checksum mismatch for {label}; download deleted, try again.")
        part.replace(dest)
        self._set("downloading", f"Downloaded {label}.")


def _pick(files: list[str], prefs: tuple[str, ...]) -> str | None:
    for p in prefs:
        p = p.lower()
        for f in files:
            stem = Path(f).stem.lower()
            if stem.endswith(("-" + p, "." + p, "_" + p)) or stem == p:
                return f
        for f in files:
            if p in Path(f).name.lower():
                return f
    return None


def _find_exe(folder: Path, name: str) -> Path | None:
    if not folder.is_dir():
        return None
    for cand in (name + ".exe", name):
        hits = sorted(folder.rglob(cand), key=lambda p: len(p.parts))
        if hits:
            return hits[0]
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _try_lock(f) -> bool | None:
    """True: locked, False: someone else has it, None: files can't be locked here."""
    try:
        if os.name == "nt":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        taken = (errno.EACCES, errno.EDEADLK) if os.name == "nt" else (errno.EAGAIN, errno.EWOULDBLOCK)
        return False if e.errno in taken else None
    return True


def _unlock(f) -> None:
    if os.name == "nt":
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(f, fcntl.LOCK_UN)


def _sha256(path: Path, on_chunk: Callable[[], None] = lambda: None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            on_chunk()
            h.update(chunk)
    return h.hexdigest()
