"""Core: prepared input -> structured order via the chosen LLM backend."""

from __future__ import annotations

import base64
import re
from itertools import combinations, product
import time
from dataclasses import dataclass, field

from t2l.config import Settings
from t2l.grammar import schema_to_gbnf
from t2l.inputs import Prepared
from t2l.llm import LLMError, chat_json, get_json

_NULLABLE_STR = {"type": ["string", "null"]}
_NULLABLE_NUM = {"type": ["number", "null"]}

ORDER_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "store": _NULLABLE_STR,
        "order_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "order_number": _NULLABLE_STR,
        "currency": {"type": ["string", "null"], "description": "ISO 4217 code, e.g. EUR"},
        "subtotal": {"type": ["number", "null"], "description": "sum of item prices before fees/discounts"},
        "charges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["label", "amount"],
                "additionalProperties": False,
            },
        },
        "total": _NULLABLE_NUM,
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "name_en": {"type": "string"},
                    "quantity": {"type": "number"},
                    "package_size": _NULLABLE_STR,
                    "unit_price": _NULLABLE_NUM,
                    "total_price": _NULLABLE_NUM,
                    "note": _NULLABLE_STR,
                },
                "required": ["name", "name_en", "quantity", "package_size", "unit_price", "total_price", "note"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["store", "order_date", "order_number", "currency", "subtotal", "charges", "total", "items"],
    "additionalProperties": False,
}


def order_schema(english: bool) -> dict:
    """ORDER_SCHEMA, without the English name unless it will be shown (it costs ~20% of the output tokens)."""
    if english:
        return ORDER_SCHEMA
    item = ORDER_SCHEMA["properties"]["items"]["items"]
    lean = {**item, "properties": {k: v for k, v in item["properties"].items() if k != "name_en"},
            "required": [k for k in item["required"] if k != "name_en"]}
    items = {**ORDER_SCHEMA["properties"]["items"], "items": lean}
    return {**ORDER_SCHEMA, "properties": {**ORDER_SCHEMA["properties"], "items": items}}

SYSTEM_PROMPT = """\
You extract the purchased items from shopping orders, receipts, invoices, order confirmation emails, \
web pages, screenshots, or plain shopping lists. The input may be messy text extracted from HTML, \
an email, or a PDF (table cells are separated by " | "), or one or more screenshots.

Return one JSON object with these fields:
- store: shop / service name (often in the header, logo or sender), or null.
- order_date: date of the order as YYYY-MM-DD, or null.
- order_number: order / invoice number, or null.
- currency: ISO code such as "EUR", or null if no prices.
- subtotal: the printed sum of the items before fees, deposits and discounts, only if explicitly labelled \
("Zwischensumme", "Subtotal", "Warenwert"); never a net/tax amount ("Netto", "MwSt"); else null.
- charges: every non-product line that changes the amount paid: delivery/service/bag fees, deposits (Pfand), \
tips, discounts, vouchers. Each as {"label", "amount"}; discounts are negative. [] if none.
- total: final amount charged for the whole order, or null.
- items: one entry per product line that was actually ordered, in the order they appear.

For each item:
- name: the product name exactly as written in the input (same language, brand and spelling), \
without the ordered quantity, price, or package size.
{name_en_rule}- quantity: how many units/packages were ordered (number, default 1). The ordered quantity is usually \
written like "2x", "2 ×", "x2", "Menge: 2", "2 Stk x 0,99" or in a quantity column. Numbers such as \
"2 Stück", "6 x 0,33 l", "10 pcs" or "500 g" printed next to the product name describe the PACKAGE, not the \
ordered quantity. For loose goods sold by weight (e.g. "0,856 kg x 1,69 EUR/kg"), use quantity 1 and put \
the weight in package_size.
- package_size: size/weight/count of ONE unit, e.g. "500 g", "1 l", "6 x 0,33 l", "10 Stück"; \
null if the input does not state it. Do not guess typical sizes; never put a price here.
- unit_price: price of one unit as a number; null if not shown.
- total_price: price of the whole line as a number; null if not shown. On most order pages, emails and \
receipts the price printed next to "2x Product" is already the line total for all units, not the unit price.
- note: very short note only if the item was substituted, missing, refunded, discounted, or free; else null.

Rules:
- Prices are plain numbers with a dot as decimal separator (convert "1,99 €" to 1.99).
- Do NOT list delivery fees, service fees, bag fees, tips, deposits (Pfand), discounts, vouchers, \
subtotals or totals as items. Do NOT list recommendations, ads, "you may also like" products, or navigation text.
- Receipt continuation lines such as "2 Stk x 0,99" or "0,500 kg x 2,99 EUR/kg" belong to the product line \
above them; they are not separate items.
- If a product appears in both a summary and a details table, list it once. A line that is repeated on a receipt \
was bought again: repeat the item, with quantity 1 and the price of that line.
- Never invent items, sizes, or prices that are not in the input.

Example 1 (order email). Input lines:
  Bio Eier | 6 Stück | 1x | 2,79 €
  Skyr Natur | 450 g | 3x | 5,97 €
  Mineralwasser 6 x 1,5 l | x2 | 1,58 €
  Liefergebühr | 1,99 €
Items:
  {"name": "Bio Eier", "quantity": 1, "package_size": "6 Stück", "unit_price": 2.79, "total_price": 2.79}
  {"name": "Skyr Natur", "quantity": 3, "package_size": "450 g", "unit_price": 1.99, "total_price": 5.97}
  {"name": "Mineralwasser", "quantity": 2, "package_size": "6 x 1,5 l", "unit_price": 0.79, "total_price": 1.58}
Charges: [{"label": "Liefergebühr", "amount": 1.99}]

Example 2 (receipt). Input lines:
  APFEL BRAEBURN          2,38 B
     2 Stk x 1,19
  TOMATEN                 1,12 B
     0,560 kg x 1,99 EUR/kg
Items:
  {"name": "APFEL BRAEBURN", "quantity": 2, "package_size": null, "unit_price": 1.19, "total_price": 2.38}
  {"name": "TOMATEN", "quantity": 1, "package_size": "0,560 kg", "unit_price": 1.12, "total_price": 1.12}
"""


@dataclass
class Result:
    order: dict
    warnings: list[str] = field(default_factory=list)
    backend: str = ""
    model: str = ""
    seconds: float = 0.0
    cost: float | None = None  # USD, when the backend reports it


# Spelled out with examples because models otherwise copy some names untranslated, mostly all-caps receipt lines.
_NAME_EN_RULE = """\
- name_en: the name in English. Translate every non-English word, also in ALL-CAPS receipt lines \
("HAFERMILCH" -> "Oat milk", "Bio Eier" -> "Organic eggs"); keep only brand names as they are. \
Repeat name only if it is already English.
"""


MAX_INSTRUCTIONS = 2000


def system_prompt(english: bool, instructions: str = "") -> str:
    prompt = SYSTEM_PROMPT.replace("{name_en_rule}", _NAME_EN_RULE if english else "")
    if instructions := instructions.strip()[:MAX_INSTRUCTIONS]:
        prompt += ("\nThe user's own instructions. Follow them even where they differ from the rules above, "
                   f"but keep the JSON fields as described:\n{instructions}\n")
    return prompt


def build_messages(prep: Prepared, english: bool = True, instructions: str = "") -> list[dict]:
    text = prep.text.strip()
    if prep.images:
        content: list[dict] = [{"type": "text", "text": "Extract the ordered items from these screenshot(s)."
                                + (f"\n\nAdditional text input:\n{text}" if text else "")}]
        for mime, data in prep.images:
            url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            content.append({"type": "image_url", "image_url": {"url": url}})
        user: dict = {"role": "user", "content": content}
    else:
        user = {"role": "user", "content": f"Extract the ordered items from this input:\n\n{text}"}
    if instructions := instructions.strip()[:MAX_INSTRUCTIONS]:
        # Repeated last, because small models otherwise list every item despite "leave out ..."
        reminder = ("\n\nBefore writing each item, check the user's instructions. Items they exclude must not "
                    f"appear in \"items\" at all:\n{instructions}")
        if isinstance(user["content"], str):
            user["content"] += reminder
        else:
            user["content"].append({"type": "text", "text": reminder.strip()})
    return [{"role": "system", "content": system_prompt(english, instructions)}, user]


def run(prep: Prepared, settings: Settings, *, backend: str | None = None, model: str | None = None,
        runtime=None, english: bool = False, instructions: str | None = None) -> Result:
    """Extract an order. `runtime` is a LocalRuntime (required for the local backend).

    `english`: also ask for English item names (only needed for the "english"/"both" name modes).
    `instructions`: the user's additions to the prompt (default: T2L_INSTRUCTIONS).
    """
    if prep.empty:
        raise LLMError("Nothing to extract: the input is empty.")
    backend = (backend or settings.backend).lower()
    instructions = settings.instructions if instructions is None else instructions
    messages = build_messages(prep, english, instructions)
    schema = order_schema(english)
    t0 = time.time()
    warnings = list(prep.warnings)
    cost = None

    if backend == "openrouter":
        if not settings.openrouter_key:
            raise LLMError("No OpenRouter key: set OPENROUTER_KEY in .env.")
        models = [model or settings.openrouter_model]
        models += [m for m in settings.openrouter_fallbacks if m not in models]
        order, used, cost = _openrouter(settings, models, messages, schema, warnings)
    elif backend == "local":
        if runtime is None:
            raise LLMError("Local backend needs a runtime.")
        if prep.images and not runtime.supports_vision():
            raise LLMError("The local model has no vision projector loaded, so it can't read screenshots. "
                           "Use OpenRouter, or a local vision model (see LOCAL_MODEL / LOCAL_VISION).")
        used = model or runtime.model_label()
        extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        order, _ = runtime.with_server(lambda url: chat_json(
            url + "/v1", used, messages, schema, extra=extra,
            grammar=schema_to_gbnf(schema), timeout=settings.local_start_timeout))
    else:
        raise LLMError(f"Unknown backend {backend!r} (use 'local' or 'openrouter').")

    # Grounding checks only make sense when we have the full source as text (not for screenshots).
    # With instructions, items may be left out on purpose, so the sums say nothing about single prices.
    order = normalize(order, source_text=None if prep.images else prep.text, fix_prices=not instructions.strip())
    order["has_english"] = english
    order["has_instructions"] = bool(instructions.strip())
    warnings += sanity_warnings(order)
    return Result(order=order, warnings=warnings, backend=backend, model=used, seconds=time.time() - t0, cost=cost)


def _openrouter(settings: Settings, models: list[str], messages, schema, warnings):
    errors = []
    for m in models:
        # A router (openrouter/free) picks a different model per request, so a busy or unsuitable pick is
        # worth retrying at once; a fixed model gets a short backoff instead.
        router = m.startswith("openrouter/")
        attempts = 4 if router else 2
        # Reasoning off: this task doesn't need it, and free reasoning models can think for minutes.
        reasoning: dict = {"enabled": False}
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                order, resp = chat_json(
                    settings.openrouter_base, m, messages, schema,
                    api_key=settings.openrouter_key,
                    headers={"X-Title": "text-to-item-list"},
                    extra={"reasoning": reasoning, "max_tokens": 8000},
                    timeout=settings.openrouter_timeout,
                )
                if m != models[0]:
                    warnings.append(f"{models[0]} was unavailable, used fallback {m}.")
                return order, resp.get("model", m), (resp.get("usage") or {}).get("cost")
            except LLMError as e:
                if e.status == 400 and "reasoning is mandatory" in str(e).lower() and not last:
                    if not router:  # this model can't turn reasoning off; keep it short instead
                        reasoning = {"effort": "low", "exclude": True}
                    continue
                if e.status == 429 and not last:  # free models are often briefly rate-limited upstream
                    time.sleep(1 if router else 3)
                    continue
                errors.append(f"• {m}: {_explain(e)}")
                break
        if errors and errors[-1].startswith(f"• {m}: Invalid OpenRouter key"):
            break
    raise LLMError("OpenRouter request failed:\n" + "\n".join(errors))


_RESET_PERIOD = {"daily": "today", "weekly": "this week", "monthly": "this month"}


def openrouter_balance(settings: Settings) -> dict | None:
    """What is left of the OpenRouter key's credit limit, or None if the key has no limit or it can't be read."""
    if not settings.openrouter_key:
        return None
    try:
        d = get_json(settings.openrouter_base + "/key", {"Authorization": f"Bearer {settings.openrouter_key}"}, timeout=10)
        left, limit = d["data"]["limit_remaining"], d["data"]["limit"]
        if left is None or limit is None:
            return None
        text = f"${max(left, 0):.2f} of ${limit:g} left"
        period = _RESET_PERIOD.get(d["data"].get("limit_reset") or "")
        return {"remaining": left, "limit": limit, "text": f"{text} {period}" if period else text}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _explain(e: LLMError) -> str:
    msg = str(e)
    if e.status == 401:
        return "Invalid OpenRouter key (check OPENROUTER_KEY in .env)."
    if "training violation" in msg.lower():
        return ("this free model's provider may train on your prompts, which your OpenRouter privacy settings "
                "block (https://openrouter.ai/settings/privacy). Pick another model or allow it there.")
    if "guardrail" in msg.lower():
        return "blocked by your OpenRouter guardrail settings."
    if e.status == 429:
        return "rate-limited upstream (free tier is busy); try again in a minute or pick another model."
    if "reasoning is mandatory" in msg.lower():
        return ("kept picking a model that can't turn reasoning off (too slow for this); other free models "
                "were busy. Try again shortly, or use the local model.")
    if e.status == 408:
        return f"{msg} (free models are sometimes queued; OPENROUTER_TIMEOUT sets the limit)."
    return msg


# ---------------------------------------------------------------- post-processing


def _num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"[^\d,.\-]", "", str(v))
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _note(v) -> str | None:
    """Receipts print a tax class ("A", "B", "7%") after each price, which small models take for a note."""
    note = _str(v)
    return None if note and re.fullmatch(r"[^\w\-−–]*(\w|\d+([.,]\d+)?\s*%)\W*", note) else note


def _str(v):
    if v is None:
        return None
    s = str(v).strip()
    return s if s and s.lower() not in {"null", "none", "n/a", "-"} else None


def _compact(s: str) -> str:
    return re.sub(r"[\s()\[\]]+", "", s.lower()).replace(",", ".").replace("×", "x")


_SEP = re.compile(r"[\s,;·\-–—(\[/]+")
_BARE_UNIT = re.compile(r"^(kg|g|gr|l|ltr|ml|lb|lbs|oz)\.?$", re.I)
_LEADING_QTY = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(?:x|×|stk\.?|pcs\.?)?\s+(?=\S)", re.I)


_MONTHS = {m: i for i, names in enumerate([
    ("jan", "januar", "january"), ("feb", "februar", "february"), ("mar", "mär", "märz", "march"),
    ("apr", "april"), ("may", "mai"), ("jun", "juni", "june"), ("jul", "juli", "july"),
    ("aug", "august"), ("sep", "sept", "september"), ("oct", "okt", "oktober", "october"),
    ("nov", "november"), ("dec", "dez", "dezember", "december")], 1) for m in names}


def _iso_date(v) -> str | None:
    """Best-effort: '20.11.2026', '22 Nov 2026', 'Mon, 23 Nov 2026 17:45', '2026-11-20T..' -> 'YYYY-MM-DD'."""
    s = _str(v)
    if not s:
        return None
    if m := re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s):
        y, mo, d = m.groups()
    elif m := re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{2,4})\b", s):
        d, mo, y = m.groups()
        if int(mo) > 12 >= int(d):  # 11/20/2026
            d, mo = mo, d
    elif m := re.search(r"\b(\d{1,2})\.?\s+([A-Za-zäÄ]{3,})\.?,?\s+(\d{4})", s):
        d, mon, y = m.groups()
        mo = _MONTHS.get(mon.lower()) or _MONTHS.get(mon.lower()[:3])
    elif m := re.search(r"\b([A-Za-z]{3,})\.?\s+(\d{1,2}),?\s+(\d{4})", s):
        mon, d, y = m.groups()
        mo = _MONTHS.get(mon.lower()) or _MONTHS.get(mon.lower()[:3])
    else:
        return s
    if not mo:
        return s
    y = int(y) + (2000 if int(y) < 100 else 0)
    try:
        return f"{y:04d}-{int(mo):02d}-{int(d):02d}"
    except ValueError:
        return s


def _strip_size(name: str, size: str | None) -> str:
    """'Milch 3,5%, 1 l' with size '1 l' -> 'Milch 3,5%'."""
    if not size:
        return name
    target = _compact(size)
    for m in _SEP.finditer(name):
        if m.start() >= 3 and _compact(name[m.end():]).rstrip(".") == target.rstrip("."):
            return name[: m.start()].rstrip(" ,;-–—(")
    return name


def _strip_qty(name: str, qty: float) -> str:
    """'2x eggs' with quantity 2 -> 'eggs'."""
    m = _LEADING_QTY.match(name)
    if m and _num(m.group(1)) == qty and len(name) - m.end() >= 2:
        return name[m.end():]
    return name


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_HAS_UNIT = re.compile(
    r"\d\s*(?:k?g|gr|mg|m?l|cl|dl|ltr|liter|litre|oz|lbs?|st(?:ü|ue)ck|stk|st|pcs|pc|pieces?|pack|er|tabs?|"
    r"kapseln|beutel|rollen|blatt|paar|bund|dosen?|flaschen?|eier|scheiben|portionen?|ct|count|x|×)\b", re.I)


_AMOUNT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(kg|gr?|mg|l|ltr|dl|cl|ml)\b", re.I)
_IN_SMALL_UNITS = {"kg": (1000, "g"), "g": (1, "g"), "gr": (1, "g"), "mg": (0.001, "g"),
                   "l": (1000, "ml"), "ltr": (1000, "ml"), "dl": (100, "ml"), "cl": (10, "ml"), "ml": (1, "ml")}


def _amount(m: re.Match) -> tuple[float, str]:
    """'1.5 kg' -> (1500, 'g'), to compare amounts across units."""
    factor, unit = _IN_SMALL_UNITS[m[2].lower()]
    return round(float(m[1]) * factor, 6), unit


def _grounded(value: str | None, source_digits: str | None) -> bool:
    """True if every number in `value` appears in the source text (commas/dots interchangeable), or is the same
    amount in another unit."""
    if not value or source_digits is None:
        return True
    amounts = {_amount(m) for m in _AMOUNT.finditer(source_digits)}
    value = _AMOUNT.sub(lambda m: "" if _amount(m) in amounts else m[0], value.replace(",", "."))
    # Compared as numbers: "1,50 l" on the receipt and "1.5 l" from the model are the same.
    printed = {float(n) for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d)", source_digits)}
    return all(float(n) in printed for n in _NUMBER.findall(value))


def normalize(order: dict, source_text: str | None = None, fix_prices: bool = True) -> dict:
    """Clean up model output. With `source_text`, drop package sizes whose numbers aren't in the input.
    With `fix_prices`, correct mixed-up unit and line prices when that makes the items add up."""
    if not isinstance(order, dict):
        order = {}
    source_digits = source_text.replace(",", ".") if source_text is not None else None
    items = []
    for it in order.get("items") or []:
        if not isinstance(it, dict):
            continue
        name = _str(it.get("name"))
        if not name:
            continue
        qty = _num(it.get("quantity"))
        qty = qty if qty and qty > 0 else 1.0
        size = _str(it.get("package_size"))
        if size and (not _grounded(size, source_digits) or not (_HAS_UNIT.search(size) or _BARE_UNIT.match(size) or size.isdigit())):
            size = None  # invented by the model, or a price/other number in the wrong field
        unit, total = _num(it.get("unit_price")), _num(it.get("total_price"))
        # Weighed goods reported as "0.856 x kg" -> 1 x "0.856 kg".
        if not qty.is_integer() and (size is None or _BARE_UNIT.match(size)):
            size = f"{qty:g} {size or 'kg'}"
            if total is None and unit is not None:
                total = round(unit * qty, 2)
            qty, unit = 1.0, total
        name_en = _str(it.get("name_en")) or name
        name = _strip_qty(_strip_size(name, size), qty)
        name_en = _strip_qty(_strip_size(name_en, size), qty)
        items.append({
            "name": name,
            "name_en": name_en,
            "quantity": qty,
            "package_size": size,
            "unit_price": unit,
            "total_price": total,
            "note": _note(it.get("note")),
        })
    currency = _str(order.get("currency"))
    out = {
        "store": _str(order.get("store")),
        "order_date": _iso_date(order.get("order_date")),
        "order_number": _str(order.get("order_number")),
        "currency": currency.upper() if currency else None,
        "subtotal": _num(order.get("subtotal")),
        "charges": [
            {"label": _str(c.get("label")) or "charge", "amount": _num(c.get("amount"))}
            for c in order.get("charges") or []
            if isinstance(c, dict) and _num(c.get("amount")) is not None
        ],
        "total": _num(order.get("total")),
        "items": items,
    }
    if source_text:
        _fix_receipt_multiples(items, source_text)
    if fix_prices:
        _fix_price_interpretation(out)
    for i in items:
        if i["quantity"] > 1 and i["unit_price"] and i["unit_price"] == i["total_price"]:
            i["unit_price"] = None  # the line total repeated as the unit price
        if i["unit_price"] is None and i["total_price"] is not None:
            i["unit_price"] = round(i["total_price"] / i["quantity"], 2)
        elif i["total_price"] is None and i["unit_price"] is not None:
            i["total_price"] = round(i["unit_price"] * i["quantity"], 2)
    return out


# Receipt continuation line under a product: "   2 Stk x   0,99" / "2 x 0,99" (not weights: "0,5 kg x 2,99").
_MULTIPLE_LINE = re.compile(r"^[ \t]*(\d{1,3})[ \t]*(?:stk\.?|st\.?|st(?:ü|ue)ck)?[ \t]*[x×*][ \t]*(\d+[.,]\d{2})[ \t]*(?:€|eur)?[ \t]*$",
                            re.I | re.M)


def _fix_receipt_multiples(items: list[dict], source_text: str) -> None:
    """Small models sometimes miss "2 Stk x 0,99" under a receipt line and report 1 x 1,98. When the line
    above names the item and the multiplication matches its line total, take the quantity from the receipt."""
    for m in _MULTIPLE_LINE.finditer(source_text):
        n, unit = int(m.group(1)), _num(m.group(2))
        if n < 2 or not unit:
            continue
        above = [ln for ln in source_text[: m.start()].splitlines() if ln.strip()]
        prev = above[-1].casefold() if above else ""
        hits = [i for i in items if i["quantity"] == 1 and i["name"].casefold() in prev
                and abs((_line_total(i) or 0) - n * unit) < 0.011]
        if len(hits) == 1:
            hits[0].update(quantity=float(n), unit_price=unit, total_price=round(n * unit, 2))


def _line_total(i: dict) -> float | None:
    if i["total_price"] is not None:
        return i["total_price"]
    if i["unit_price"] is not None:
        return i["unit_price"] * i["quantity"]
    return None


def _items_target(order: dict) -> list[float]:
    """What the item line totals should add up to: the subtotal, or total minus fees/discounts."""
    out = []
    if order.get("subtotal") is not None:
        out.append(order["subtotal"])
    charges = order.get("charges") or []
    # Without charges, a total that differs from the subtotal means that the model missed a fee or discount.
    if order.get("total") is not None and (charges or not out):
        out.append(round(order["total"] - sum(c["amount"] for c in charges), 2))
    return out


def _fix_price_interpretation(order: dict) -> None:
    """Small models confuse unit price and line total on some multi-unit lines.

    Each multi-unit line has a few readings (the number the model saw was the line total, or the unit
    price). Change as few lines as possible so the items add up exactly to the subtotal (or total minus
    charges). Only act on a unique best fix; otherwise leave the model's answer alone.
    """
    anchors = _items_target(order)
    items = order["items"]
    if not anchors or any(_line_total(i) is None for i in items):
        return

    def matches(s: float) -> bool:
        return any(abs(s - a) < 0.015 for a in anchors)

    as_given = sum(_line_total(i) for i in items)
    if matches(as_given):
        return
    choices: list[tuple[dict, list[tuple[float, float, float]]]] = []  # item -> [(delta, unit, total)]
    for i in items:
        q = i["quantity"]
        if q <= 1:
            continue
        cur = _line_total(i)
        alts = {}
        for v in {x for x in (i["unit_price"], i["total_price"]) if x is not None}:
            for unit, total in ((round(v / q, 2), v), (v, round(v * q, 2))):
                if abs(total - cur) > 0.005:
                    alts[(unit, total)] = (total - cur, unit, total)
        if alts:
            choices.append((i, list(alts.values())))
    if not choices or len(choices) > 8:
        return
    for k in range(1, len(choices) + 1):
        hits = []
        for subset in combinations(choices, k):
            for picks in product(*(alts for _, alts in subset)):
                if matches(as_given + sum(p[0] for p in picks)):
                    hits.append(list(zip((it for it, _ in subset), picks)))
        if len(hits) == 1:
            for item, (_, unit, total) in hits[0]:
                item["unit_price"], item["total_price"] = unit, total
            return
        if hits:
            return  # ambiguous


def sanity_warnings(order: dict) -> list[str]:
    w = []
    if not order["items"]:
        w.append("No items found.")
    totals = [i["total_price"] for i in order["items"]]
    if not totals or any(t is None for t in totals):
        return w
    s = round(sum(totals), 2)
    # Lines with a note (refunded, missing, free...) may or may not be counted in the order's sums.
    s_noted = round(sum(i["total_price"] for i in order["items"] if not i.get("note")), 2)
    targets = _items_target(order)
    if targets and not any(abs(t - x) < 0.015 for t in targets for x in (s, s_noted)):
        expected = targets[0]
        what = "the order's subtotal" if order.get("subtotal") is not None else "the total minus fees/discounts"
        w.append(f"Item prices add up to {s:.2f} but {what} is {expected:.2f} (difference {expected - s:+.2f}). "
                 + ("Your instructions may have left items out; otherwise an item or price is missing or misread."
                    if order.get("has_instructions") and s < expected else
                    "An item or price may be missing or misread; please double-check."))
    return w
