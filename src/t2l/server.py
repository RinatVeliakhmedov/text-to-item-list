"""Local web UI: a stdlib HTTP server with a few JSON endpoints and one static page."""

from __future__ import annotations

import atexit
import base64
import json
import signal
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from t2l import extract, inputs
from t2l.config import LOOPBACK_HOSTS, TESTED_PAID_MODELS, Settings
from t2l.formatting import FormatOptions, render
from t2l.llama_runtime import LocalRuntime
from t2l.llm import LLMError, get_json

STATIC = Path(__file__).parent / "static"
PAGES = {  # path -> (file, content type)
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/sw.js": ("sw.js", "text/javascript; charset=utf-8"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
    "/icon-maskable-512.png": ("icon-maskable-512.png", "image/png"),
}
_models_cache: tuple[float, list] = (0.0, [])
MAX_PARALLEL_EXTRACTIONS = 4


class RequestError(Exception):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


def host_allowed(settings: Settings, host_header: str) -> bool:
    """Only answer under known names, so that a web page can't reach this server by pointing its own domain at
    it (DNS rebinding)."""
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        host = host[1:].partition("]")[0]
    else:
        host = host.partition(":")[0]
    allowed = {*LOOPBACK_HOSTS, *settings.allowed_hosts}
    if settings.web_host not in ("0.0.0.0", "::"):
        allowed.add(settings.web_host.lower())
    return "*" in allowed or host in allowed


class App:
    def __init__(self, settings: Settings):
        self.s = settings
        self.runtimes: dict[str, LocalRuntime] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_PARALLEL_EXTRACTIONS)

    def check_backend(self, backend: str) -> None:
        if backend not in self.s.web_backends:
            raise RequestError(f"The {backend!r} backend is not available on this server.", 403)

    def requested_runtime(self, body: dict) -> LocalRuntime:
        """The runtime a browser asked for. A model name can mean a download and a URL a request to any address,
        so with overrides off only the configured ones are accepted."""
        self.check_backend("local")
        model, url = (body.get("model") or "").strip(), body.get("local_url")
        if url is not None:
            url = url.strip().rstrip("/")
        if not self.s.allow_overrides:
            if model not in ("", self.s.local_model) or (url or "") not in ("", self.s.local_url):
                raise RequestError("This server doesn't allow choosing another local model or URL.", 403)
            url = None
        return self.runtime(model, url)

    def requested_openrouter_model(self, body: dict) -> str | None:
        model = (body.get("model") or "").strip()
        ok = {"", "openrouter/free", self.s.openrouter_model, *self.s.openrouter_fallbacks, *TESTED_PAID_MODELS}
        if not self.s.allow_overrides and model not in ok and not model.endswith(":free"):
            raise RequestError(f"This server doesn't allow the model {model!r}.", 403)
        return model or None

    def runtime(self, model: str | None = None, url: str | None = None) -> LocalRuntime:
        """One runtime per (model, url) combination; only one llama-server runs at a time. Without `url`, the
        configured one applies; an empty one means running llama.cpp ourselves."""
        s = self.s.with_overrides(local_model=model)
        if url is not None:
            s = replace(s, local_url=url)
        key = f"{s.local_model}|{s.local_url}"
        with self._lock:
            if key not in self.runtimes:
                self.runtimes[key] = LocalRuntime(s)
            return self.runtimes[key]

    def config(self) -> dict:
        return {
            "backend": self.s.backend if self.s.backend in self.s.web_backends else self.s.web_backends[0],
            "backends": list(self.s.web_backends),
            "allow_overrides": self.s.allow_overrides,
            "max_upload_mb": self.s.max_upload_mb,
            "instructions": self.s.instructions,
            "local_model": self.s.local_model,
            "local_url": self.s.local_url,
            "openrouter_model": self.s.openrouter_model,
            "openrouter_fallbacks": list(self.s.openrouter_fallbacks),
            "has_openrouter_key": bool(self.s.openrouter_key),
            "local": self.runtime().info() if "local" in self.s.web_backends else None,
        }

    def extract(self, body: dict) -> dict:
        backend = body.get("backend") or self.s.backend
        self.check_backend(backend)
        rt = model = None
        if backend == "local":
            rt = self.requested_runtime(body)  # the runtime already knows its model
        else:
            model = self.requested_openrouter_model(body)
        if not self._slots.acquire(blocking=False):
            raise RequestError("Busy with other requests; try again in a moment.", 429)
        try:
            return self._extract(body, backend, model, rt)
        finally:
            self._slots.release()

    def _extract(self, body: dict, backend: str, model: str | None, rt: LocalRuntime | None) -> dict:
        prep = inputs.Prepared()
        if body.get("html"):
            prep.add_text("pasted page", inputs.html_to_text(body["html"]))
        elif body.get("text", "").strip():
            inputs.add_text_input(prep, body["text"])
        for f in body.get("files") or []:
            if not isinstance(f.get("data"), str):
                raise RequestError(f"{f.get('name') or 'A file'} arrived without its content. Please add it again.", 400)
            data = base64.b64decode(f["data"])
            inputs.add_file(prep, f.get("name") or "file", data, f.get("type"))
        inputs.finalize(prep, self.s.max_input_chars)

        opts = FormatOptions.from_dict(body.get("options"))
        instructions = body.get("instructions")
        res = extract.run(prep, self.s, backend=backend, model=model, runtime=rt, english=opts.needs_english,
                          instructions=instructions if isinstance(instructions, str) else None)
        return {
            "order": res.order,
            "text": render(res.order, opts),
            "warnings": res.warnings,
            "checks": extract.sanity_warnings(res.order),  # the part of the warnings that edits can resolve
            "backend": res.backend,
            "model": res.model,
            "seconds": round(res.seconds, 1),
            "cost": res.cost,
            "sources": prep.sources,
        }

    def openrouter_models(self) -> list[dict]:
        """Tested paid models first, then the free ones."""
        global _models_cache
        ts, cached = _models_cache
        if cached and time.time() - ts < 3600:
            return cached
        data = get_json("https://openrouter.ai/api/v1/models", {"User-Agent": "text-to-item-list"}).get("data", [])
        out = []
        for m in data:
            mid = m.get("id", "")
            free = mid.endswith(":free") or mid == "openrouter/free"
            if not free and mid not in TESTED_PAID_MODELS:
                continue
            mods = (m.get("architecture") or {}).get("input_modalities") or []
            params = m.get("supported_parameters") or []
            out.append({"id": mid, "name": m.get("name", mid), "free": free, "vision": "image" in mods,
                        "structured": "structured_outputs" in params, "context": m.get("context_length")})
        out.sort(key=lambda m: (m["free"], TESTED_PAID_MODELS.index(m["id"]) if not m["free"] else 0,
                                m["id"] != "openrouter/free", not m["structured"], m["id"]))
        _models_cache = (time.time(), out)
        return out

    def shutdown(self) -> None:
        for rt in list(self.runtimes.values()):
            rt.stop_if_started_here()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "t2l"
        timeout = 120  # seconds a connection may stall while sending its request

        def log_message(self, fmt, *args):  # quieter console
            if not self.path.startswith(("/api/local/status", "/api/health")):
                sys.stderr.write("[t2l] %s %s\n" % (self.command, self.path))

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                raise RequestError("Bad Content-Length.")
            if n > app.s.max_upload_mb * 1024 * 1024:
                raise RequestError(f"Too large: the limit is {app.s.max_upload_mb} MB.", 413)
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            except ValueError:
                body = None
            if not isinstance(body, dict):
                raise RequestError("Expected a JSON object.")
            return body

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            if host_allowed(app.s, host):
                return True
            self._json({"error": f"This server doesn't answer to {host[:200]!r}. "
                                 "Add the name to T2L_ALLOWED_HOSTS to allow it."}, 403)
            return False

        def _same_origin(self) -> bool:
            # Block cross-site requests from other web pages to this local server.
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            return origin is None or origin.split("://", 1)[-1] == host

        def do_GET(self):
            if not self._host_ok():
                return None
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                return self._json({"ok": True})
            if path in PAGES:
                name, ctype = PAGES[path]
                return self._send(200, (STATIC / name).read_bytes(), ctype)
            if path == "/api/config":
                return self._json(app.config())
            if path == "/api/local/status":
                q = {k: v[0] for k, v in parse_qs(self.path.partition("?")[2], keep_blank_values=True).items()}
                try:
                    return self._json(app.requested_runtime({"model": q.get("model"), "local_url": q.get("url")}).info())
                except RequestError as e:
                    return self._json({"error": str(e)}, e.code)
            if path == "/api/openrouter/balance":
                offered = "openrouter" in app.s.web_backends
                return self._json({"balance": extract.openrouter_balance(app.s) if offered else None})
            if path == "/api/openrouter/models":
                try:
                    app.check_backend("openrouter")
                    return self._json(app.openrouter_models())
                except RequestError as e:
                    return self._json({"error": str(e)}, e.code)
                except Exception as e:  # noqa: BLE001
                    return self._json({"error": str(e)}, 502)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self._host_ok():
                return None
            path = self.path.split("?", 1)[0]
            if path == "/share":  # normally handled in the browser by sw.js; this is for when it isn't running yet
                self.send_response(303)
                self.send_header("Location", "/?share-failed=1")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if not self._same_origin():
                return self._json({"error": "cross-origin request refused"}, 403)
            try:
                body = self._body()
                if path == "/api/extract":
                    return self._json(app.extract(body))
                if path == "/api/format":
                    return self._json({"text": render(body["order"], FormatOptions.from_dict(body.get("options"))),
                                       "checks": extract.sanity_warnings(body["order"])})
                if path == "/api/local/start":
                    rt = app.requested_runtime(body)
                    for other in list(app.runtimes.values()):  # one model in VRAM at a time
                        if other is not rt:
                            other.stop_if_started_here()
                    rt.start_async()
                    return self._json(rt.info())
                if path == "/api/local/stop":
                    rt = app.requested_runtime(body)
                    rt.stop()
                    return self._json(rt.info())
            except RequestError as e:
                return self._json({"error": str(e)}, e.code)
            except LLMError as e:
                return self._json({"error": str(e)}, 502)
            except Exception as e:  # noqa: BLE001
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._json({"error": "not found"}, 404)

    return Handler


def serve(settings: Settings, port: int | None = None, open_browser: bool = True, prewarm: bool = True) -> int:
    app = App(settings)
    port = port or settings.web_port
    # 0.0.0.0 means "every address", which is not one a browser can open.
    url = f"http://{'127.0.0.1' if settings.web_host == '0.0.0.0' else settings.web_host}:{port}/"
    try:
        httpd = ThreadingHTTPServer((settings.web_host, port), make_handler(app))
    except OSError as e:
        print(f"[t2l] cannot listen on {settings.web_host}:{port}: {e}", file=sys.stderr)
        print(f"[t2l] is it already running? open {url}", file=sys.stderr)
        return 1
    print(f"[t2l] web UI at {url}  (Ctrl+C to quit)", file=sys.stderr)

    atexit.register(app.shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (app.shutdown(), sys.exit(0)))
    # `docker stop` and systemd send SIGTERM: shut down like Ctrl+C does.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if prewarm and settings.backend == "local" and "local" in settings.web_backends:
        app.runtime().start_async()
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[t2l] shutting down...", file=sys.stderr)
    finally:
        httpd.server_close()
        app.shutdown()
    return 0
