"""The web server's protections, tested over real HTTP on a random port."""

import hashlib
import http.client
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from t2l import extract, server
from t2l.config import Settings
from t2l.llama_runtime import LocalRuntime
from t2l.llm import LLMError, post_json


@pytest.fixture
def serve():
    running = []

    def start(**settings):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(server.App(Settings(**settings))))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        running.append(httpd)

        def request(method, path, body=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
            data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
            c.request(method, path, data, {k.replace("_", "-"): v for k, v in headers.items()})
            r = c.getresponse()
            return r.status, r.read()

        return request

    yield start
    for h in running:
        h.shutdown()
        h.server_close()


@pytest.fixture
def fake_run(monkeypatch):
    calls = []

    def run(prep, settings, **kw):
        calls.append(kw)
        return extract.Result(order=extract.normalize({"items": [{"name": "Milk"}]}), model=kw["model"] or "default")

    monkeypatch.setattr(server.extract, "run", run)
    return calls


LOCKED = {"web_host": "0.0.0.0", "web_backends": ("openrouter",), "backend": "openrouter", "allow_overrides": False}


def test_only_answers_to_known_host_names(serve):
    req = serve(**LOCKED, allowed_hosts=("box.example.ts.net",))
    for host in ("localhost:8765", "127.0.0.1", "[::1]:8765", "box.example.ts.net:8447", "BOX.example.ts.net"):
        assert req("GET", "/", Host=host)[0] == 200, host
    for host in ("evil.example", "0.0.0.0", "box.example.ts.net.evil.example", ""):
        assert req("GET", "/", Host=host)[0] == 403, host
        assert req("POST", "/api/extract", {"text": "milk"}, Host=host)[0] == 403, host


def test_cross_origin_posts_are_refused(serve, fake_run):
    req = serve()
    assert req("POST", "/api/extract", {"text": "milk", "backend": "openrouter"}, Origin="https://evil.example")[0] == 403
    assert not fake_run


def test_locked_server_refuses_overrides(serve, fake_run):
    req = serve(**LOCKED)
    for body in ({"backend": "local"}, {"backend": "nope"}, {"model": "some/expensive-model"}):
        assert req("POST", "/api/extract", {"text": "milk", **body})[0] == 403, body
    assert req("POST", "/api/local/start", {})[0] == 403
    assert req("GET", "/api/local/status?url=http://169.254.169.254")[0] == 403
    assert not fake_run
    for model in ("", "openrouter/free", "x/y:free", "qwen/qwen4-35b-a3b"):
        assert req("POST", "/api/extract", {"text": "milk", "model": model})[0] == 200, model


def test_locked_server_keeps_its_own_local_model(serve):
    req = serve(web_host="0.0.0.0", allow_overrides=False)
    assert req("GET", "/api/local/status")[0] == 200
    assert req("GET", "/api/local/status?model=evil/repo:Q4")[0] == 403
    assert req("POST", "/api/local/start", {"local_url": "http://10.0.0.1"})[0] == 403


def test_bad_and_oversized_bodies(serve, fake_run):
    req = serve(max_upload_mb=1)
    assert req("POST", "/api/extract", b"[]")[0] == 400
    assert req("POST", "/api/extract", b"{nope")[0] == 400
    assert req("POST", "/api/extract", b"", Content_Length="-1")[0] == 400
    assert req("POST", "/api/extract", b"", Content_Length=str(2**30))[0] == 413
    assert not fake_run


def test_overrides_default_to_off_when_listening_on_the_network(monkeypatch):
    monkeypatch.setenv("T2L_HOST", "0.0.0.0")
    assert Settings.from_env().allow_overrides is False
    monkeypatch.setenv("T2L_HOST", "127.0.0.1")
    assert Settings.from_env().allow_overrides is True
    monkeypatch.setenv("T2L_ALLOWED_HOSTS", "pc.example.ts.net")  # behind a proxy
    assert Settings.from_env().allow_overrides is False


def test_web_backends_limit_and_set_the_default(monkeypatch):
    monkeypatch.delenv("T2L_BACKEND", raising=False)
    monkeypatch.setenv("T2L_WEB_BACKENDS", "openrouter")
    s = Settings.from_env()
    assert (s.web_backends, s.backend) == (("openrouter",), "openrouter")


def test_health_and_config(serve):
    req = serve(**LOCKED, openrouter_key="secret-key")
    assert req("GET", "/api/health")[0] == 200
    status, body = req("GET", "/api/config")
    assert status == 200 and b"secret-key" not in body
    assert json.loads(body)["backends"] == ["openrouter"]


def test_app_files_for_installing_and_sharing(serve):
    req = serve(**LOCKED)
    manifest = json.loads(req("GET", "/manifest.webmanifest")[1])
    for icon in manifest["icons"]:
        status, body = req("GET", icon["src"])
        assert status == 200 and body.startswith(b"\x89PNG"), icon
    assert req("GET", "/sw.js")[0] == 200
    assert req("GET", "/../config.py")[0] == 404
    # Shares are handled by sw.js; without it, the server only sends the browser back to the page.
    assert req("POST", "/share", b"x")[0] == 303
    assert req("POST", manifest["share_target"]["action"], b"x", Origin="null")[0] == 303


def test_format_rechecks_the_sums_of_an_edited_order(serve):
    req = serve()
    order = extract.normalize({"subtotal": 5.0, "items": [{"name": "Milk", "quantity": 2, "total_price": 3.0}]})
    assert "add up" in json.loads(req("POST", "/api/format", {"order": order})[1])["checks"][0]
    order["items"][0]["total_price"] = 5.0
    res = json.loads(req("POST", "/api/format", {"order": order})[1])
    assert res["checks"] == [] and "2 × Milk" in res["text"]


def test_openrouter_is_not_contacted_when_not_offered(serve):
    assert serve(web_backends=("local",))("GET", "/api/openrouter/models")[0] == 403


@pytest.fixture
def web():
    """A server that answers every request with the given bytes and headers."""
    servers = []

    def start(body: bytes, length: int | None = None):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body) if length is None else length))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.do_GET()

            def log_message(self, *a):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        servers.append(httpd)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{httpd.server_port}/"

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


@pytest.mark.parametrize("body,length", [(b"<html>oops</html>", None), (b'{"a": 1', 5000)])
def test_broken_replies_let_the_fallback_models_run(web, body, length):
    with pytest.raises(LLMError):
        post_json(web(body, length), {})


def test_incomplete_or_damaged_downloads_are_not_kept(web, tmp_path):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    dest = tmp_path / "model.gguf"
    with pytest.raises(LLMError, match="Run again to resume"):
        rt._download(web(b"half", 8), dest, "model")
    assert not dest.exists() and (tmp_path / "model.gguf.part").read_bytes() == b"half"
    (tmp_path / "model.gguf.part").unlink()
    with pytest.raises(LLMError, match="Checksum"):
        rt._download(web(b"changed"), dest, "model", "0" * 64)
    assert not dest.exists() and not (tmp_path / "model.gguf.part").exists()
    rt._download(web(b"good"), dest, "model", hashlib.sha256(b"good").hexdigest())
    assert dest.read_bytes() == b"good"


def test_stop_interrupts_a_start(tmp_path, monkeypatch):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    monkeypatch.setattr(rt, "_start", lambda: rt._wait_ready("http://127.0.0.1:9", None))
    rt.start_async()
    while rt.status != "starting":
        time.sleep(0.01)
    t0 = time.perf_counter()
    rt.stop()
    assert time.perf_counter() - t0 < 10 and rt.info()["status"] == "stopped"


@pytest.mark.parametrize("model", ["owner/repo\\..\\..\\x", "../x", "a/b/c", "nothing"])
def test_model_names_cannot_leave_the_model_folder(tmp_path, model):
    with pytest.raises(LLMError, match="LOCAL_MODEL"):
        LocalRuntime(Settings(runtime_dir=tmp_path, local_model=model), verbose=False).resolve_model()


def test_two_processes_start_the_model_once(tmp_path, monkeypatch):
    started = []

    def start(self):
        started.append(self)
        time.sleep(0.3)
        self._write_state({"url": "http://127.0.0.1:9", "model_key": self._model_key()})
        return "http://127.0.0.1:9"

    monkeypatch.setattr(LocalRuntime, "_start", start)
    monkeypatch.setattr(LocalRuntime, "_health", staticmethod(lambda url, timeout=2: 200))
    runtimes = [LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False) for _ in range(3)]
    urls = []
    threads = [threading.Thread(target=lambda rt=rt: urls.append(rt.ensure_running())) for rt in runtimes]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert len(started) == 1 and urls == ["http://127.0.0.1:9"] * 3


@pytest.mark.parametrize("how", ["timeout", "stop"])
def test_an_unfinished_start_leaves_nothing_running(tmp_path, monkeypatch, how):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path, local_start_timeout=1 if how == "timeout" else 60), verbose=False)
    monkeypatch.setattr(rt, "server_command", lambda: [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(rt, "resolve_model", lambda: (tmp_path / "m.gguf", None))
    procs = []
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: procs.append(popen(*a, **k)) or procs[-1])
    rt.start_async()
    while not procs:
        time.sleep(0.01)
    if how == "stop":
        rt.stop()
    procs[0].wait(15)
    while rt.status == "starting":
        time.sleep(0.01)
    assert rt.status == ("stopped" if how == "stop" else "error")
    assert not rt.state_file.exists()


def test_only_llama_cpp_is_ever_stopped(web, tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr("t2l.llama_runtime.os.kill", lambda *a: killed.append(a))
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    rt._write_state({"pid": 4242, "url": web(b"some other program").rstrip("/")})
    assert rt.stop() and not killed and not rt.state_file.exists()


def test_a_server_that_does_not_stop_is_not_forgotten(web, tmp_path, monkeypatch):
    monkeypatch.setattr("t2l.llama_runtime.os.kill", lambda *a: None)
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    rt._write_state({"pid": 4242, "url": web(b'{"status": "ok"}').rstrip("/")})
    with pytest.raises(LLMError, match="Could not stop"):
        rt.stop()
    assert rt.state_file.exists()


def test_stop_does_not_wait_for_a_stalled_download(tmp_path, monkeypatch):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    release = threading.Event()

    def stalled():
        rt.status = "downloading"
        release.wait(30)
        rt._check_cancelled()

    monkeypatch.setattr(rt, "_start", stalled)
    rt.start_async()
    while rt.status != "downloading":
        time.sleep(0.01)
    t0 = time.perf_counter()
    assert rt.stop() and time.perf_counter() - t0 < 8 and rt.status == "stopped"
    release.set()
    with rt._lock:  # the start has given up
        assert rt.status == "stopped"


def test_outdated_partial_download_starts_over(tmp_path, monkeypatch):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    (tmp_path / "m.gguf.part").write_bytes(b"old and longer")

    class Reply(io.BytesIO):
        status, headers = 200, {"Content-Length": "3"}

    def urlopen(req, timeout):
        if req.has_header("Range"):
            raise urllib.error.HTTPError(req.full_url, 416, "", {}, None)
        return Reply(b"new")

    monkeypatch.setattr("t2l.llama_runtime.urllib.request.urlopen", urlopen)
    rt._download("http://example.invalid/m", tmp_path / "m.gguf", "model")
    assert (tmp_path / "m.gguf").read_bytes() == b"new"


def test_relative_model_paths_work_from_another_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.gguf").write_bytes(b"")
    model, _ = LocalRuntime(Settings(runtime_dir=tmp_path, local_model="./m.gguf"), verbose=False).resolve_model()
    assert model.is_absolute()


def test_stop_also_reaches_starts_that_are_waiting(tmp_path, monkeypatch):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    started, results = [], []

    def start():
        started.append(1)
        rt.status = "downloading"
        while len(started) == 1:
            rt._check_cancelled()
            time.sleep(0.01)
        return "http://new"

    def extraction():
        try:
            results.append(rt.ensure_running())
        except LLMError as e:
            results.append(str(e))

    monkeypatch.setattr(rt, "_start", start)
    rt.start_async()
    while not started:
        time.sleep(0.01)
    waiting = threading.Thread(target=extraction)
    waiting.start()
    time.sleep(0.1)
    rt.stop()
    waiting.join(10)
    assert len(started) == 1 and results == ["The local model was stopped."] and rt.status == "stopped"
    assert rt.ensure_running() == "http://new"  # asked for after the stop


def test_automatic_cleanup_spares_the_server_of_another_process(tmp_path, monkeypatch):
    killed, kill = [], os.kill
    # Popen.terminate() uses os.kill too, except on Windows.
    monkeypatch.setattr("t2l.llama_runtime.os.kill", lambda pid, sig: kill(pid, sig) if pid > 0 else killed.append(pid))
    monkeypatch.setattr(LocalRuntime, "_is_llama", staticmethod(lambda url: True))
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    rt.started_here = True
    rt._proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    rt._write_state({"pid": -5, "url": "http://127.0.0.1:9"})
    proc = rt._proc
    rt.stop_if_started_here()
    proc.wait(10)  # its own leftover is gone
    assert not killed and rt.state_file.exists()


def test_setup_waits_for_a_start(tmp_path, monkeypatch):
    settings = Settings(runtime_dir=tmp_path)
    page, setup = LocalRuntime(settings, verbose=False), LocalRuntime(settings, verbose=False)
    monkeypatch.setattr(setup, "server_command", lambda: ["llama"])
    monkeypatch.setattr(setup, "resolve_model", lambda: (tmp_path / "m.gguf", None))
    done = []
    with page._only_one_start():
        t = threading.Thread(target=lambda: done.append(setup.prepare()))
        t.start()
        time.sleep(0.5)
        assert not done
    t.join(10)
    assert done == [(["llama"], tmp_path / "m.gguf", None)]


def test_folders_that_cannot_be_locked(tmp_path, monkeypatch):
    def fail(*a):
        raise OSError(95, "not supported")

    monkeypatch.setattr("t2l.llama_runtime.msvcrt.locking" if sys.platform == "win32"
                        else "t2l.llama_runtime.fcntl.flock", fail)
    with LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)._only_one_start():
        pass


def test_each_llama_cpp_variant_has_its_own_folder(tmp_path, monkeypatch):
    fetched = []

    def download(self, bin_dir):
        fetched.append(bin_dir)
        bin_dir.mkdir(parents=True)
        (bin_dir / "llama-server").write_bytes(b"")

    monkeypatch.setattr(LocalRuntime, "_download_llama", download)
    monkeypatch.setattr("t2l.llama_runtime.platform.system", lambda: "Linux")
    for variant in ("vulkan", "cpu", "vulkan"):
        LocalRuntime(Settings(runtime_dir=tmp_path, llama_variant=variant), verbose=False).server_command()
    assert len(fetched) == 2 and fetched[0] != fetched[1]


@pytest.mark.parametrize("headers", [{"Content-Range": "bytes 3-5/6"}, {}])
def test_resuming_without_a_length(tmp_path, monkeypatch, headers):
    class Reply(io.BytesIO):
        status = 206

    Reply.headers = headers
    (tmp_path / "m.part").write_bytes(b"abc")
    monkeypatch.setattr("t2l.llama_runtime.urllib.request.urlopen", lambda *a, **k: Reply(b"def"))
    LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)._download("http://example.invalid/m", tmp_path / "m", "m")
    assert (tmp_path / "m").read_bytes() == b"abcdef"


def test_an_empty_url_turns_the_configured_one_off(serve):
    configured = "http://127.0.0.1:9"
    status = "/api/local/status?url="
    assert json.loads(serve(local_url=configured, allow_overrides=True)("GET", status)[1])["status"] == "stopped"
    assert json.loads(serve(local_url=configured, allow_overrides=False)("GET", status)[1])["url"] == configured


def test_file_without_content_is_refused(serve):
    code, reply = serve()("POST", "/api/extract", {"backend": "local", "files": [{"name": "a.jpg", "data": None}]})
    assert code == 400 and b"a.jpg" in reply


def test_a_newer_start_does_not_revive_a_stopped_request(tmp_path, monkeypatch):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    monkeypatch.setattr(rt, "_running_url", lambda: "http://ready")
    before = rt._stops
    rt.stop()
    with pytest.raises(LLMError, match="stopped"):
        rt.ensure_running(before)
    assert rt.ensure_running() == "http://ready"


@pytest.mark.parametrize("stopped_by_user", [False, True])
def test_a_request_survives_another_process_stopping_the_server(tmp_path, monkeypatch, stopped_by_user):
    rt = LocalRuntime(Settings(runtime_dir=tmp_path), verbose=False)
    urls = iter(["http://first", "http://second"])
    monkeypatch.setattr(rt, "_start", lambda: next(urls))
    monkeypatch.setattr(rt, "_health", lambda url, timeout=2: None)

    def use(url):
        if url == "http://first":
            if stopped_by_user:
                rt.stop()
            raise LLMError("connection reset")
        return url

    if stopped_by_user:
        with pytest.raises(LLMError, match="was stopped"):
            rt.with_server(use)
    else:
        assert rt.with_server(use) == "http://second"
