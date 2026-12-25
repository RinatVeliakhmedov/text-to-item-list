"""Render a normalized order dict as plain text in various styles."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass, fields

STYLES = ("bullets", "numbered", "table", "csv", "tsv", "json", "custom")
DEFAULT_TEMPLATE = "- {qty} × {name}[, {size}][ — {price}][ ({note})]"
NAME_MODES = ("original", "english", "both")
CURRENCY_SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£", "JPY": "¥", "CHF": "CHF", "PLN": "zł", "SEK": "kr",
                    "NOK": "kr", "DKK": "kr", "CZK": "Kč", "TRY": "₺", "INR": "₹", "RUB": "₽", "UAH": "₴"}


@dataclass
class FormatOptions:
    style: str = "bullets"
    names: str = "original"
    quantity: bool = True
    size: bool = True
    unit_price: bool = False
    total_price: bool = True
    notes: bool = True
    summary: bool = True
    template: str = DEFAULT_TEMPLATE  # one item, for style "custom"; see _custom()

    @property
    def needs_english(self) -> bool:
        return (self.names != "original" or self.style == "json"
                or (self.style == "custom" and any(m[2] == "english" for m in _TEMPLATE_TOKEN.finditer(self.template))))

    @classmethod
    def from_dict(cls, d: dict | None) -> "FormatOptions":
        d = d or {}
        known = {f.name for f in fields(cls)}
        opts = cls(**{k: v for k, v in d.items() if k in known})
        if opts.style not in STYLES:
            opts.style = "bullets"
        if opts.names not in NAME_MODES:
            opts.names = "original"
        if not isinstance(opts.template, str) or not opts.template.strip():
            opts.template = DEFAULT_TEMPLATE
        opts.template = opts.template[:1000]
        return opts

    def to_dict(self) -> dict:
        return asdict(self)


def fmt_qty(q: float) -> str:
    return str(int(q)) if float(q).is_integer() else f"{q:g}"


def fmt_money(v: float | None, currency: str | None, symbol: bool = True) -> str:
    if v is None:
        return ""
    s = f"{v:.2f}"
    if not symbol:
        return s
    sym = CURRENCY_SYMBOLS.get(currency or "", currency or "")
    return f"{s} {sym}".strip()


def display_name(item: dict, mode: str) -> str:
    orig, en = item["name"], item.get("name_en") or item["name"]
    if mode == "english":
        return en
    if mode == "both" and en.strip().lower() != orig.strip().lower():
        return f"{orig} ({en})"
    return orig


def summary_line(order: dict, item_count: bool = True) -> str:
    parts = [p for p in (order.get("store"), order.get("order_date")) if p]
    if order.get("order_number"):
        parts.append(f"Order {order['order_number']}")
    if item_count:
        n = len(order["items"])
        parts.append(f"{n} item{'s' if n != 1 else ''}")
    if order.get("total") is not None:
        parts.append(f"Total {fmt_money(order['total'], order.get('currency'))}")
    return " · ".join(parts)


def render(order: dict, opts: FormatOptions | dict | None = None) -> str:
    if not isinstance(opts, FormatOptions):
        opts = FormatOptions.from_dict(opts)
    if opts.style == "json":
        return json.dumps({k: v for k, v in order.items() if k not in ("has_english", "has_instructions")}, ensure_ascii=False, indent=2)
    if opts.style in ("csv", "tsv"):
        return _delimited(order, opts, "," if opts.style == "csv" else "\t")
    if opts.style == "table":
        return _table(order, opts)
    if opts.style == "custom":
        return _custom(order, opts)
    return _list(order, opts)


_TEMPLATE_TOKEN = re.compile(r"\\(.)|\{(\w+)\}|(\[)|(\])|(.)", re.S)
_ESCAPES = {"n": "\n", "t": "\t"}


def fill_template(template: str, values: dict[str, str]) -> str:
    """Replace {placeholders}. A [part in brackets] disappears when a value in it is empty, and loses its
    brackets otherwise. Brackets without a placeholder, like the "[ ]" of a checkbox, are ordinary text, and so
    are unknown {names}. A backslash makes the next character ordinary; \\t and \\n are a tab and a new line."""
    # Each level: [text so far, has a placeholder, has an empty one]
    stack: list[list] = [["", False, False]]
    for esc, name, opening, closing, char in _TEMPLATE_TOKEN.findall(template):
        if opening:
            stack.append(["", False, False])
        elif closing and len(stack) > 1:
            text, filled, empty = stack.pop()
            if not filled:
                text = f"[{text}]"
            stack[-1][0] += "" if empty else text
        elif name and name in values:
            stack[-1][0] += values[name]
            stack[-1][1] = True
            stack[-1][2] |= not values[name]
        else:
            stack[-1][0] += _ESCAPES.get(esc, esc) or (f"{{{name}}}" if name else closing or char)
    while len(stack) > 1:  # a "[" that was never closed
        text = stack.pop()[0]
        stack[-1][0] += "[" + text
    return stack[0][0]


def _custom(order: dict, opts: FormatOptions) -> str:
    cur = order.get("currency")
    lines = []
    if opts.summary and (s := summary_line(order)):
        lines += [s, ""]
    for n, it in enumerate(order["items"], 1):
        lines.append(fill_template(opts.template, {
            "n": str(n),
            "qty": fmt_qty(it["quantity"]),
            "name": display_name(it, opts.names),
            "original": it["name"],
            "english": it.get("name_en") or it["name"],
            "size": it.get("package_size") or "",
            "price": fmt_money(it.get("total_price"), cur),
            "unit_price": fmt_money(it.get("unit_price"), cur),
            "note": it.get("note") or "",
            "store": order.get("store") or "",
            "date": order.get("order_date") or "",
            "order": order.get("order_number") or "",
        }))
    return "\n".join(lines)


def _list(order: dict, opts: FormatOptions) -> str:
    cur = order.get("currency")
    lines = []
    if opts.summary and (s := summary_line(order)):
        lines += [s, ""]
    for n, it in enumerate(order["items"], 1):
        prefix = f"{n}. " if opts.style == "numbered" else "- "
        text = display_name(it, opts.names)
        if opts.quantity:
            text = f"{fmt_qty(it['quantity'])} × {text}"
        if opts.size and it.get("package_size"):
            text += f", {it['package_size']}"
        price_bits = []
        if opts.total_price and it.get("total_price") is not None:
            price_bits.append(fmt_money(it["total_price"], cur))
        if opts.unit_price and it.get("unit_price") is not None:
            unit = fmt_money(it["unit_price"], cur)
            # Unit price alone, or as "(x each)" when it differs from the line total.
            if not price_bits:
                price_bits.append(f"{unit} each")
            elif it["quantity"] != 1:
                price_bits.append(f"({unit} each)")
        if price_bits:
            text += " — " + " ".join(price_bits)
        if opts.notes and it.get("note"):
            text += f" [{it['note']}]"
        lines.append(prefix + text)
    return "\n".join(lines)


def _columns(order: dict, opts: FormatOptions, symbol: bool) -> tuple[list[str], list[list[str]]]:
    cur = order.get("currency")
    has_notes = opts.notes and any(i.get("note") for i in order["items"])
    has_size = opts.size and any(i.get("package_size") for i in order["items"])
    has_unit = opts.unit_price and any(i.get("unit_price") is not None for i in order["items"])
    has_total = opts.total_price and any(i.get("total_price") is not None for i in order["items"])
    head = ["Item"] if opts.names != "both" else ["Item", "English"]
    if opts.names == "english":
        head = ["Item (English)"]
    if opts.quantity:
        head.append("Qty")
    if has_size:
        head.append("Size")
    if has_unit:
        head.append("Unit price")
    if has_total:
        head.append("Total")
    if has_notes:
        head.append("Note")
    rows = []
    for it in order["items"]:
        if opts.names == "both":
            row = [it["name"], it.get("name_en") or it["name"]]
        else:
            row = [display_name(it, opts.names)]
        if opts.quantity:
            row.append(fmt_qty(it["quantity"]))
        if has_size:
            row.append(it.get("package_size") or "")
        if has_unit:
            row.append(fmt_money(it.get("unit_price"), cur, symbol))
        if has_total:
            row.append(fmt_money(it.get("total_price"), cur, symbol))
        if has_notes:
            row.append(it.get("note") or "")
        rows.append(row)
    return head, rows


def _table(order: dict, opts: FormatOptions) -> str:
    head, rows = _columns(order, opts, symbol=True)
    numeric = {"Qty", "Unit price", "Total"}

    def esc(s: str) -> str:
        return s.replace("|", "\\|")

    widths = [max(len(h), *(len(esc(r[i])) for r in rows)) if rows else len(h) for i, h in enumerate(head)]
    out = []
    if opts.summary and (s := summary_line(order)):
        out += [s, ""]
    out.append("| " + " | ".join(h.ljust(w) for h, w in zip(head, widths)) + " |")
    out.append("|" + "|".join(("-" * (w + 1) + ":") if h in numeric else ("-" * (w + 2))
                              for h, w in zip(head, widths)) + "|")
    for r in rows:
        cells = [esc(c).rjust(w) if h in numeric else esc(c).ljust(w) for c, h, w in zip(r, head, widths)]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _delimited(order: dict, opts: FormatOptions, delim: str) -> str:
    head, rows = _columns(order, opts, symbol=False)
    # A name like "=HYPERLINK(...)" from a malicious order must stay text in a spreadsheet.
    text = [h not in ("Qty", "Unit price", "Total") for h in head]
    rows = [["'" + c if is_text and c.startswith(("=", "+", "-", "@", "\t", "\r")) else c
             for c, is_text in zip(r, text)] for r in rows]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delim, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue().rstrip("\n")
