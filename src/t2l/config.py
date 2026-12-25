"""Settings, read from environment variables and the project's .env file.

Every setting has a sensible default; see .env.example for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path


def _find_root() -> Path:
    """Project root: the folder holding pyproject.toml (editable install), else CWD."""
    if os.environ.get("T2L_HOME"):
        return Path(os.environ["T2L_HOME"]).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "t2l").is_dir():
            return parent
    return Path.cwd()


ROOT = _find_root()

DEFAULT_LOCAL_MODEL = "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
# OpenRouter's free router picks any available free model that supports the request (structured output,
# images) and is allowed by the account's privacy settings. The fallbacks are free models whose providers don't
# train on prompts, tried if the router fails or times out.
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_OPENROUTER_FALLBACKS = "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free"
# Cheap paid models that scored 100% in tests/eval_models.py (Dec 2026, about $0.0002-0.0005 per order), best
# first (see docs/models.md). Offered in the UI; also the only paid models visitors can pick when overrides are off.
TESTED_PAID_MODELS = (
    "qwen/qwen4-35b-a3b",
    "deepseek/deepseek-v4.1-flash-1214",
    "openai/gpt-6-luna",
    "google/gemma-4-26b-a4b-it",
    "thinkingmachines/inkling-2-mini",
    "anthropic/claude-haiku-5.5",
)
DEFAULT_LLAMA_BUILD = "b12722"
BACKENDS = ("local", "openrouter")
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, optional quotes, # comments.

    Values already present in the process environment win.
    """
    if not path.is_file():
        return
    data = path.read_bytes()
    # `echo ... > .env` writes UTF-16 in Windows PowerShell 5.
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for raw in data.decode(encoding).splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = _env(name, "")
    if not v:
        return default
    return v.lower() in {"1", "true", "yes", "on"}


def _env_list(name: str) -> tuple[str, ...]:
    return tuple(v.strip().lower() for v in _env(name).split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    backend: str = "local"  # "local" or "openrouter"

    # OpenRouter
    openrouter_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_fallbacks: tuple[str, ...] = ()
    openrouter_base: str = "https://openrouter.ai/api/v1"
    openrouter_timeout: int = 60  # seconds per model before moving on to the next fallback

    # Local LLM
    local_url: str = ""  # use an already-running OpenAI-compatible server; disables auto-start
    local_model: str = DEFAULT_LOCAL_MODEL  # "hf-user/repo:QUANT" or a path to a .gguf file
    local_mmproj: str = ""  # path to a vision projector .gguf (only for a local .gguf model path)
    local_vision: bool = True  # download/load the model's vision projector (needed for screenshots)
    llama_bin: str = ""  # existing llama-server (or unified `llama`) binary; default: auto-download
    llama_build: str = DEFAULT_LLAMA_BUILD  # llama.cpp release tag to download
    llama_variant: str = "vulkan"  # Windows/Linux build flavour: vulkan, cpu, cuda-13.5, rocm-10.0, ...
    local_ctx: int = 32768
    local_gpu_layers: int = 999
    local_port: int = 0  # 0 = pick a free port
    local_extra_args: str = ""
    local_start_timeout: int = 600  # seconds to wait for the model to load
    local_sleep_idle: int = 900  # unload weights from VRAM after this many idle seconds (-1 = never)

    # Web UI
    web_host: str = "127.0.0.1"
    web_port: int = 8765
    web_backends: tuple[str, ...] = BACKENDS  # backends the web UI offers
    allowed_hosts: tuple[str, ...] = ()  # extra host names the web UI answers to ("*" = any)
    allow_overrides: bool = True  # let the browser choose local models/URLs and any OpenRouter model
    max_upload_mb: int = 25

    runtime_dir: Path = field(default_factory=lambda: ROOT / ".runtime")
    max_input_chars: int = 60000
    instructions: str = ""  # the user's own additions to the prompt

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        fallbacks = _env("OPENROUTER_FALLBACK_MODELS", DEFAULT_OPENROUTER_FALLBACKS)
        runtime = _env("T2L_RUNTIME_DIR")
        host = _env("T2L_HOST", "127.0.0.1") or "127.0.0.1"
        allowed_hosts = _env_list("T2L_ALLOWED_HOSTS")
        offered = tuple(b for b in BACKENDS if b in _env_list("T2L_WEB_BACKENDS")) or BACKENDS
        return cls(
            backend=_env("T2L_BACKEND", offered[0]).lower() or offered[0],
            openrouter_key=_env("OPENROUTER_KEY") or _env("OPENROUTER_API_KEY"),
            openrouter_model=_env("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            openrouter_fallbacks=tuple(m.strip() for m in fallbacks.split(",") if m.strip()),
            openrouter_timeout=_env_int("OPENROUTER_TIMEOUT", 60),
            local_url=_env("LOCAL_LLM_URL").rstrip("/"),
            local_model=_env("LOCAL_MODEL", DEFAULT_LOCAL_MODEL),
            local_mmproj=_env("LOCAL_MMPROJ"),
            local_vision=_env_bool("LOCAL_VISION", True),
            llama_bin=_env("LLAMA_SERVER_BIN"),
            llama_build=_env("LLAMA_CPP_BUILD", DEFAULT_LLAMA_BUILD),
            llama_variant=_env("LLAMA_CPP_VARIANT", "vulkan"),
            local_ctx=_env_int("LOCAL_CTX", 32768),
            local_gpu_layers=_env_int("LOCAL_GPU_LAYERS", 999),
            local_port=_env_int("LOCAL_PORT", 0),
            local_extra_args=_env("LOCAL_EXTRA_ARGS"),
            local_start_timeout=_env_int("LOCAL_START_TIMEOUT", 600),
            local_sleep_idle=_env_int("LOCAL_SLEEP_IDLE", 900),
            web_host=host,
            web_port=_env_int("T2L_PORT", 8765),
            web_backends=offered,
            allowed_hosts=allowed_hosts,
            # Safe by default: once other machines can connect, they don't get to choose what this one runs.
            # Extra host names mean a proxy such as `tailscale serve`, even when listening on this machine only.
            allow_overrides=_env_bool("T2L_ALLOW_OVERRIDES", host in LOOPBACK_HOSTS and not allowed_hosts),
            max_upload_mb=_env_int("T2L_MAX_UPLOAD_MB", 25),
            runtime_dir=Path(runtime).resolve() if runtime else ROOT / ".runtime",
            max_input_chars=_env_int("T2L_MAX_INPUT_CHARS", 60000),
            instructions=_env("T2L_INSTRUCTIONS"),
        )

    def with_overrides(self, **kw) -> "Settings":
        kw = {k: v for k, v in kw.items() if v not in (None, "")}
        return replace(self, **kw) if kw else self
