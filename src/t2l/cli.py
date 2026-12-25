"""Command line interface.

    t2l                         open the web UI
    t2l web [--port N]          same, with options
    t2l x FILE... [-c] [opts]   extract from files / stdin (-) / clipboard (-c)
    t2l llm start|stop|status   manage the local llama.cpp server
    t2l setup                   download llama.cpp + the local model ahead of time
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from t2l import extract, inputs
from t2l.config import Settings
from t2l.formatting import DEFAULT_TEMPLATE, NAME_MODES, STYLES, FormatOptions, render
from t2l.llama_runtime import LocalRuntime
from t2l.llm import LLMError

COLUMN_KEYS = ("quantity", "size", "unit_price", "total_price", "notes")


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("backend")
    g.add_argument("-b", "--backend", choices=["local", "openrouter"], help="LLM backend (default: T2L_BACKEND or local)")
    g.add_argument("-m", "--model", help="OpenRouter model id, or local model spec (hf-user/repo:QUANT or .gguf path)")
    g.add_argument("--url", help="use an already-running OpenAI-compatible local server (no auto-start)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="t2l", description="Turn order confirmations into a clean item list.")
    sub = p.add_subparsers(dest="cmd")

    w = sub.add_parser("web", help="run the web UI (default)")
    w.add_argument("--port", type=int)
    w.add_argument("--no-browser", action="store_true")
    w.add_argument("--no-prewarm", action="store_true", help="don't start the local model until it's needed")
    _add_backend_args(w)

    x = sub.add_parser("x", aliases=["extract"], help="extract items from files, stdin or the clipboard")
    x.add_argument("inputs", nargs="*", help="files (.txt .html .eml .pdf .png ...) or - for stdin")
    x.add_argument("-c", "--clipboard", action="store_true", help="read input from the clipboard")
    x.add_argument("-f", "--format", dest="style", choices=STYLES, default="bullets")
    x.add_argument("-n", "--names", choices=NAME_MODES, default="original", help="item name language")
    x.add_argument("--columns", default="quantity,size,total_price,notes",
                   help=f"comma list from: {','.join(COLUMN_KEYS)} (default: %(default)s)")
    x.add_argument("--template", metavar="TEXT",
                   help=f"your own format for one item (see the README), e.g. {DEFAULT_TEMPLATE!r}")
    x.add_argument("--instructions", metavar="TEXT",
                   help="extra instructions for the model, e.g. 'leave out pet food' (default: T2L_INSTRUCTIONS)")
    x.add_argument("--no-summary", action="store_true", help="omit the store/date/total line")
    x.add_argument("--copy", action="store_true", help="also copy the result to the clipboard")
    x.add_argument("--keep-server", action="store_true", help="leave the local model running afterwards")
    x.add_argument("--raw", action="store_true", help="print the cleaned input text instead of calling the LLM")
    _add_backend_args(x)

    llm = sub.add_parser("llm", help="manage the local llama.cpp server")
    llm.add_argument("action", choices=["start", "stop", "status", "log"])
    _add_backend_args(llm)

    s = sub.add_parser("setup", help="download llama.cpp and the local model now")
    _add_backend_args(s)
    return p


def settings_from_args(args) -> Settings:
    s = Settings.from_env()
    backend = getattr(args, "backend", None)
    model = getattr(args, "model", None)
    over = {"backend": backend, "local_url": (getattr(args, "url", None) or "").rstrip("/") or None}
    if model:
        if (backend or s.backend) == "openrouter":
            over["openrouter_model"] = model
        else:
            over["local_model"] = model
    return s.with_overrides(**over)


def cmd_extract(args) -> int:
    s = settings_from_args(args)
    prep = inputs.Prepared()
    if args.clipboard:
        import pyperclip

        inputs.add_text_input(prep, pyperclip.paste() or "", "clipboard")
    for item in args.inputs:
        if item == "-":
            inputs.add_text_input(prep, sys.stdin.read(), "stdin")
        else:
            path = Path(item)
            if not path.is_file():
                print(f"error: no such file: {item}", file=sys.stderr)
                return 2
            inputs.add_file(prep, path.name, path.read_bytes())
    if not args.inputs and not args.clipboard:
        if sys.stdin.isatty():
            print("error: give files, '-' for stdin, or -c for the clipboard", file=sys.stderr)
            return 2
        inputs.add_text_input(prep, sys.stdin.read(), "stdin")
    inputs.finalize(prep, s.max_input_chars)

    if args.raw:
        print(prep.text)
        for mime, data in prep.images:
            print(f"[image {mime}, {len(data):,} bytes]")
        return 0

    cols = {c.strip() for c in args.columns.split(",") if c.strip()}
    unknown = cols - set(COLUMN_KEYS)
    if unknown:
        print(f"error: unknown column(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    opts = FormatOptions(style="custom" if args.template else args.style, names=args.names,
                         summary=not args.no_summary, template=args.template or DEFAULT_TEMPLATE,
                         **{k: k in cols for k in COLUMN_KEYS})

    rt = LocalRuntime(s)
    try:
        res = extract.run(prep, s, runtime=rt, english=opts.needs_english, instructions=args.instructions)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if not args.keep_server:
            rt.stop_if_started_here()

    out = render(res.order, opts)
    print(out)
    for w in res.warnings:
        print(f"[t2l] note: {w}", file=sys.stderr)
    print(f"[t2l] {len(res.order['items'])} items via {res.backend}:{res.model} in {res.seconds:.1f}s"
          + (f" (${res.cost:.5f})" if res.cost else ""), file=sys.stderr)
    if args.copy:
        import pyperclip

        pyperclip.copy(out)
        print("[t2l] copied to clipboard", file=sys.stderr)
    if res.cost and (balance := extract.openrouter_balance(s)):
        print(f"[t2l] OpenRouter key: {balance['text']}", file=sys.stderr)
    return 0


def cmd_llm(args) -> int:
    s = settings_from_args(args)
    rt = LocalRuntime(s)
    if args.action == "start":
        try:
            url = rt.ensure_running()
        except LLMError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"running at {url} (stop with: t2l llm stop)")
    elif args.action == "stop":
        print("stopped" if rt.stop() else "not running")
    elif args.action == "log":
        print(rt.log_tail(60))
    else:
        st = rt._read_state()
        if s.local_url:
            print(f"external server: {s.local_url}")
        elif st and rt._health(st["url"]) is not None:
            print(json.dumps({k: st[k] for k in ("url", "pid", "model", "mmproj")}, indent=2))
        else:
            print("not running")
    return 0


def cmd_setup(args) -> int:
    s = settings_from_args(args)
    rt = LocalRuntime(s)
    try:
        command, model, mmproj = rt.prepare()
        print("llama.cpp:", " ".join(command))
        print("model:    ", model)
        print("mmproj:   ", mmproj or "(none)")
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.cmd in ("x", "extract"):
        return cmd_extract(args)
    if args.cmd == "llm":
        return cmd_llm(args)
    if args.cmd == "setup":
        return cmd_setup(args)
    from t2l.server import serve

    return serve(settings_from_args(args) if args.cmd == "web" else Settings.from_env(),
                 port=getattr(args, "port", None), open_browser=not getattr(args, "no_browser", False),
                 prewarm=not getattr(args, "no_prewarm", False))
