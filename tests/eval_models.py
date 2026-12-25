"""Score models against tests/samples/*.expected.json.

    uv run python tests/eval_models.py --backend local --model ggml-org/gemma-4-E4B-it-GGUF:Q4_0
    uv run python tests/eval_models.py --backend openrouter --model google/gemma-4-31b-it:free
    uv run python tests/eval_models.py ... --only order_email --show
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from t2l import extract, inputs
from t2l.config import Settings
from t2l.formatting import render
from t2l.llama_runtime import LocalRuntime

SAMPLES = Path(__file__).parent / "samples"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return re.sub(r"[^a-z0-9.]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


def tokens(s: str) -> set[str]:
    return {t for t in norm(s).split() if len(t) > 1}


def match(expected: dict, got: list[dict]) -> int | None:
    want = tokens(expected["name"])
    best, best_score = None, 0.0
    for i, g in enumerate(got):
        have = tokens(g["name"]) | tokens(g.get("name_en") or "")
        score = len(want & have) / len(want) if want else 0
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 0.5 else None


def score(exp: dict, order: dict) -> dict:
    got = order["items"]
    used: set[int] = set()
    found = qty_ok = price_ok = price_n = size_ok = size_n = 0
    problems = []
    required = [e for e in exp["items"] if not e.get("optional")]
    for e in exp["items"]:
        i = match(e, [g if k not in used else {"name": ""} for k, g in enumerate(got)])
        if i is None:
            if not e.get("optional"):
                problems.append(f"missing: {e['name']}")
            continue
        used.add(i)
        g = got[i]
        if e.get("optional"):
            continue
        found += 1
        if abs(g["quantity"] - e["quantity"]) < 1e-6:
            qty_ok += 1
        else:
            problems.append(f"qty {e['name']}: {g['quantity']} != {e['quantity']}")
        if "total_price" in e:
            price_n += 1
            if g["total_price"] is not None and abs(g["total_price"] - e["total_price"]) < 0.011:
                price_ok += 1
            else:
                problems.append(f"price {e['name']}: {g['total_price']} != {e['total_price']}")
        if "size" in e:
            size_n += 1
            if g.get("package_size") and norm(e["size"]).replace(" ", "") in norm(g["package_size"].replace(",", ".")).replace(" ", ""):
                size_ok += 1
            else:
                problems.append(f"size {e['name']}: {g.get('package_size')!r} !~ {e['size']!r}")
    extras = [g["name"] for k, g in enumerate(got) if k not in used]
    for x in extras:
        problems.append(f"extra: {x}")
    for f in exp.get("forbidden", []):
        if any(norm(f) in norm(g["name"]) for g in got):
            problems.append(f"forbidden item present: {f}")
    if exp.get("total") is not None and (order.get("total") is None or abs(order["total"] - exp["total"]) > 0.011):
        problems.append(f"total {order.get('total')} != {exp['total']}")
    if exp.get("order_date") and order.get("order_date") != exp["order_date"]:
        problems.append(f"date {order.get('order_date')} != {exp['order_date']}")
    if exp.get("store") and norm(exp["store"]) not in norm(order.get("store") or ""):
        problems.append(f"store {order.get('store')!r} != {exp['store']!r}")
    n = len(required)
    points = found + qty_ok + price_ok + size_ok - 2 * len(extras)
    max_points = n * 2 + price_n + size_n
    return {"found": f"{found}/{n}", "qty": f"{qty_ok}/{found}", "price": f"{price_ok}/{price_n}",
            "size": f"{size_ok}/{size_n}", "extras": len(extras), "score": max(points, 0) / max_points,
            "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="local")
    ap.add_argument("--model")
    ap.add_argument("--url")
    ap.add_argument("--only")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the local server running")
    ap.add_argument("--english", action="store_true", help="also ask for English names")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    s = Settings.from_env()
    over = {"backend": args.backend, "local_url": args.url}
    if args.model:
        over["openrouter_model" if args.backend == "openrouter" else "local_model"] = args.model
    if args.backend == "openrouter" and args.model:
        over["openrouter_fallbacks"] = ()  # score exactly this model
    s = s.with_overrides(**over)
    rt = LocalRuntime(s, verbose=False)
    if args.backend == "local":
        t0 = time.time()
        rt.ensure_running()
        print(f"model load: {time.time() - t0:.1f}s")

    rows, total_score, total_cost = [], 0.0, 0.0
    for exp_file in sorted(SAMPLES.glob("*.expected.json")):
        name = exp_file.name.removesuffix(".expected.json")
        if args.only and args.only not in name:
            continue
        src = next(p for p in SAMPLES.glob(name + ".*") if not p.name.endswith(".expected.json"))
        exp = json.loads(exp_file.read_text(encoding="utf-8"))
        prep = inputs.Prepared()
        inputs.add_file(prep, src.name, src.read_bytes())
        try:
            res = extract.run(prep, s, runtime=rt, english=args.english)
        except Exception as e:  # noqa: BLE001
            rows.append((name, None, str(e)[:200]))
            continue
        sc = score(exp, res.order)
        total_score += sc["score"]
        total_cost += res.cost or 0
        rows.append((name, sc, f"{res.seconds:.1f}s" + (f" {res.model}" if args.backend == "openrouter" else "")))
        if args.show:
            print(f"\n=== {name}\n" + render(res.order, {"unit_price": True, "names": "both" if args.english else "original"}))

    print(f"\n{'sample':24} {'score':>6} found  qty   price size  extra time")
    for name, sc, t in rows:
        if sc is None:
            print(f"{name:24} ERROR {t}")
            continue
        print(f"{name:24} {sc['score']:6.0%} {sc['found']:6} {sc['qty']:5} {sc['price']:5} {sc['size']:5} {sc['extras']:5} {t}")
        for p in sc["problems"]:
            print(f"{'':26}- {p}")
    n = len([r for r in rows])
    print(f"\nOVERALL {total_score / max(n, 1):.0%}  ({args.backend}: {args.model or 'default'})  ${total_cost:.5f} total")
    if not args.keep:
        rt.stop_if_started_here()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
