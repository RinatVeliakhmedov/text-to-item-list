import os
import time
from email.message import EmailMessage
from pathlib import Path

from t2l import inputs
from t2l.extract import normalize, sanity_warnings
from t2l.formatting import FormatOptions, render

SAMPLES = Path(__file__).parent / "samples"


def item(name, qty=1, size=None, unit=None, total=None, **kw):
    return {"name": name, "name_en": kw.get("en", name), "quantity": qty, "package_size": size,
            "unit_price": unit, "total_price": total, "note": kw.get("note")}


def order(items, **kw):
    return {"store": kw.get("store"), "order_date": None, "order_number": None, "currency": "EUR",
            "subtotal": kw.get("subtotal"), "total": kw.get("total"), "items": items}


def test_strip_size_and_qty_from_name():
    o = normalize(order([item("Milch 3,5%, 1 l", size="1 l"), item("2x eggs (10)", qty=2, size="10"),
                         item("Spaghetti n.5 500g", size="500 g"), item("3 bananas", qty=3)]))
    assert [i["name"] for i in o["items"]] == ["Milch 3,5%", "eggs", "Spaghetti n.5", "bananas"]


def test_size_not_stripped_when_it_is_the_whole_name():
    o = normalize(order([item("1 l", size="1 l")]))
    assert o["items"][0]["name"] == "1 l"


def test_weighed_goods():
    o = normalize(order([item("BANANE", qty=0.856, size="kg", unit=1.69, total=1.45)]))
    i = o["items"][0]
    assert (i["quantity"], i["package_size"], i["total_price"]) == (1, "0.856 kg", 1.45)


def test_fill_missing_prices():
    o = normalize(order([item("A", qty=2, unit=1.5), item("B", qty=4, total=2.0)]))
    assert o["items"][0]["total_price"] == 3.0
    assert o["items"][1]["unit_price"] == 0.5


def test_price_flip_only_when_subtotal_confirms():
    # Model read the line total 5.96 as a unit price -> 23.84; subtotal says otherwise.
    o = normalize(order([item("Monster", qty=4, unit=5.96, total=23.84), item("Rice", total=2.19)],
                        subtotal=8.15))
    assert o["items"][0]["total_price"] == 5.96 and o["items"][0]["unit_price"] == 1.49
    # Same reading, but the total confirms the model -> keep.
    o = normalize(order([item("Monster", qty=4, unit=5.96, total=23.84), item("Rice", total=2.19)],
                        total=26.03))
    assert o["items"][0]["total_price"] == 23.84
    # No anchor -> keep.
    o = normalize(order([item("Monster", qty=4, unit=5.96, total=23.84)]))
    assert o["items"][0]["total_price"] == 23.84


def test_partial_price_flip_uses_smallest_matching_subset():
    # Alpro read correctly; Milch and Lindt line totals were taken as unit prices.
    items = [item("Alpro", qty=2, unit=2.29, total=4.58), item("Milch", qty=3, unit=4.17, total=12.51),
             item("Lindt", qty=2, unit=5.58, total=11.16), item("Brot", total=1.0)]
    o = normalize(order(items, subtotal=15.33))
    got = {i["name"]: (i["unit_price"], i["total_price"]) for i in o["items"]}
    assert got == {"Alpro": (2.29, 4.58), "Milch": (1.39, 4.17), "Lindt": (2.79, 5.58), "Brot": (1.0, 1.0)}


def test_price_fix_uses_total_minus_charges():
    # Model read "2 Stk x 0,99" as a 0.99 line total; total 7.96 includes 0.25 deposit.
    o = order([item("Milch", total=1.49), item("Gouda", total=2.79), item("Brezel", qty=2, unit=0.5, total=0.99),
               item("Banane", total=1.45)], total=7.96)
    o["charges"] = [{"label": "Pfand", "amount": 0.25}]
    o = normalize(o)
    b = o["items"][2]
    assert (b["unit_price"], b["total_price"]) == (0.99, 1.98)
    assert o["charges"] == [{"label": "Pfand", "amount": 0.25}]
    assert sanity_warnings(o) == []


def test_size_without_unit_dropped():
    o = normalize(order([item("A", size="1,49 B"), item("B", size="0,99"), item("C", size="6 x 0,33 l")]),
                  source_text="A 1,49 B  B 0,99  C 6 x 0,33 l")
    assert [i["package_size"] for i in o["items"]] == [None, None, "6 x 0,33 l"]


def test_invented_sizes_dropped():
    src = "BIO VOLLMILCH 3,8%  1,49\nWasser 6 x 1,5 l  4,99\nBrot 500g 2,00\nBANANE 0,856 kg x 1,69"
    o = normalize(order([item("Milch", size="1 L"), item("Wasser", size="6 x 1.5 l"), item("Brot", size="500 g"),
                         item("Banane", qty=0.856, size="kg", total=1.45)]), source_text=src)
    assert [i["package_size"] for i in o["items"]] == [None, "6 x 1.5 l", "500 g", "0.856 kg"]
    # Without source text (screenshots) nothing is dropped.
    assert normalize(order([item("Milch", size="1 L")]))["items"][0]["package_size"] == "1 L"


def test_dates_normalized():
    from t2l.extract import _iso_date

    assert _iso_date("20.11.2026") == "2026-11-20"
    assert _iso_date("22 Nov 2026, 19:05") == "2026-11-22"
    assert _iso_date("Mon, 23 Nov 2026 17:45:10 +0100") == "2026-11-23"
    assert _iso_date("23. Dezember 2026") == "2026-12-23"
    assert _iso_date("November 5, 2026") == "2026-11-05"
    assert _iso_date("2026-11-20T18:12") == "2026-11-20"
    assert _iso_date("yesterday") == "yesterday"


def test_numbers_with_decimal_comma():
    o = normalize(order([item("X", unit="1,99 €", total="1.234,50")]))
    assert o["items"][0]["unit_price"] == 1.99 and o["items"][0]["total_price"] == 1234.5


def test_sanity_warning_on_subtotal_mismatch():
    o = normalize(order([item("A", total=1.0)], subtotal=2.0))
    assert any("subtotal" in w for w in sanity_warnings(o))


def test_render_styles():
    o = normalize(order([item("Hafermilch", qty=2, size="1 l", total=4.58, en="Oat milk"),
                         item("Brot", total=2.0, en="Bread", note="substituted")],
                        store="Kiezkorb", total=6.58))
    bullets = render(o, FormatOptions())
    assert bullets.splitlines()[0] == "Kiezkorb · 2 items · Total 6.58 €"
    assert "- 2 × Hafermilch, 1 l — 4.58 €" in bullets
    assert "- 1 × Brot — 2.00 € [substituted]" in bullets
    both = render(o, {"names": "both", "unit_price": True, "summary": False})
    assert both.splitlines()[0] == "- 2 × Hafermilch (Oat milk), 1 l — 4.58 € (2.29 € each)"
    table = render(o, {"style": "table", "summary": False})
    assert table.splitlines()[0].startswith("| Item ")
    assert "| Hafermilch |" in table
    csv = render(o, {"style": "csv", "names": "both"})
    assert csv.splitlines()[0] == "Item,English,Qty,Size,Total,Note"
    assert csv.splitlines()[1] == "Hafermilch,Oat milk,2,1 l,4.58,"
    numbered = render(o, {"style": "numbered", "quantity": False, "total_price": False, "summary": False})
    assert numbered == "1. Hafermilch, 1 l\n2. Brot [substituted]"


def test_html_input_cleanup():
    prep = inputs.Prepared()
    inputs.add_file(prep, "x.html", (SAMPLES / "order_email.html").read_bytes())
    assert "Alpro Haferdrink Barista" in prep.text
    assert "2x | 4,58 €" in prep.text
    assert "Danke für deine Bestellung! Hier ist" not in prep.text  # hidden pre-header removed
    assert "{" not in prep.text  # no CSS


def test_pasted_text_detects_html_and_email():
    assert inputs.looks_like_html("<table><tr><td>a</td></tr></table>")
    prep = inputs.Prepared()
    inputs.add_text_input(prep, (SAMPLES / "shipped_email.eml").read_text(encoding="utf-8"))
    assert "Salatgurke, 1 Stück | 2 | 1,38 €" in prep.text
    assert "Subject: Deine Bestellung" in prep.text


def test_pdf_attachment_in_email():
    prep = inputs.Prepared()
    inputs.add_file(prep, "m.eml", (SAMPLES / "invoice_email.eml").read_bytes())
    assert "Kerrygold Original Irische Butter 250 g" in prep.text


def test_image_detection():
    prep = inputs.Prepared()
    inputs.add_file(prep, "clip", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    assert prep.images and prep.images[0][0] == "image/png" and not prep.text


def test_receipt_multiple_line_sets_quantity():
    src = "LAUGENBREZEL                   1,98 B\n   2 Stk x      0,99\nBANANE   1,45 B\n   0,856 kg x  1,69 EUR/kg\n"
    o = normalize(order([item("LAUGENBREZEL", unit=1.98, total=1.98), item("BANANE", total=1.45)]), source_text=src)
    brezel, banane = o["items"]
    assert (brezel["quantity"], brezel["unit_price"], brezel["total_price"]) == (2, 0.99, 1.98)
    assert banane["quantity"] == 1


def test_receipt_multiple_needs_matching_total():
    src = "BREZEL   2,50 B\n   2 Stk x 0,99\n"
    o = normalize(order([item("BREZEL", total=2.50)]), source_text=src)
    assert o["items"][0]["quantity"] == 1


def test_grammar_is_compact_and_complete():
    import re

    from t2l.extract import ORDER_SCHEMA, order_schema
    from t2l.grammar import schema_to_gbnf

    g = schema_to_gbnf(order_schema(False))
    assert "name_en" not in g and "name_en" in schema_to_gbnf(ORDER_SCHEMA)
    defined = set(re.findall(r"^([\w-]+) ::=", g, re.M))
    outside_literals = re.sub(r'"(?:\\.|[^"\\])*"|\[[^\]]*\]', "", g)
    used = set(re.findall(r"[a-z][\w-]*", outside_literals)) - {"u"}
    assert used <= defined, used - defined  # every rule that is referenced exists
    assert "\\n" not in g  # no newlines or indentation allowed in the output


def test_openrouter_balance(monkeypatch):
    from t2l import extract
    from t2l.config import Settings

    s = Settings(openrouter_key="k")

    def reply(**data):
        monkeypatch.setattr(extract, "get_json", lambda *a, **kw: {"data": data})
        return extract.openrouter_balance(s)

    assert reply(limit=5, limit_remaining=4.9705, limit_reset="monthly")["text"] == "$4.97 of $5 left this month"
    assert reply(limit=5, limit_remaining=-0.01, limit_reset=None)["text"] == "$0.00 of $5 left"
    assert reply(limit=None, limit_remaining=None, limit_reset=None) is None
    assert reply() is None
    assert extract.openrouter_balance(Settings()) is None


def test_line_total_repeated_as_unit_price():
    o = normalize(order([item("Milk", qty=3, unit=4.17, total=4.17), item("Free", qty=2, unit=0, total=0)], subtotal=4.17))
    assert [(i["unit_price"], i["total_price"]) for i in o["items"]] == [(1.39, 4.17), (0, 0)]


def test_custom_template():
    from t2l.formatting import fill_template

    v = {"qty": "2", "name": "Milk", "size": "", "price": "2.58 €", "note": ""}
    assert fill_template("- {qty} × {name}[, {size}][ — {price}][ ({note})]", v) == "- 2 × Milk — 2.58 €"
    assert fill_template("- [ ] {name}", v) == "- [ ] Milk"  # a checkbox, not an optional part
    assert fill_template("[{name}[ ({size})]]", v) == "Milk"
    assert fill_template(r"{name}\t{qty}\n\[{price}\]", v) == "Milk\t2\n[2.58 €]"
    assert fill_template("{nope} [open {name} ] ] {", v) == "{nope} open Milk  ] {"
    assert fill_template("[open {name}", v) == "[open Milk"
    assert fill_template("{name}", {"name": "{qty} [x]"}) == "{qty} [x]"  # values are never read as a template


def test_custom_style():
    o = normalize(order([item("Milch", qty=2, size="1 l", total=2.58, en="Milk")], store="Shop"))
    opts = {"style": "custom", "template": "{n}. {original}/{english} {qty}x {size} {unit_price} @{store}", "summary": False}
    assert render(o, opts) == "1. Milch/Milk 2x 1 l 1.29 € @Shop"
    assert FormatOptions.from_dict(opts).needs_english
    assert not FormatOptions.from_dict({**opts, "style": "bullets"}).needs_english
    assert FormatOptions.from_dict({"style": "custom", "template": None}).template.startswith("- {qty}")


def test_user_instructions_are_added_to_the_prompt():
    from t2l.extract import MAX_INSTRUCTIONS, build_messages, system_prompt
    from t2l.inputs import Prepared

    assert system_prompt(False, "  ") == system_prompt(False)
    assert system_prompt(False, "Leave out pet food.").endswith("Leave out pet food.\n")
    assert len(system_prompt(False, "x" * 9999)) < len(system_prompt(False)) + MAX_INSTRUCTIONS + 300
    # Small models only leave items out when the instructions come last as well.
    text, image = Prepared(text="1 Milk"), Prepared(text="", images=[("image/png", b"x")])
    assert build_messages(text, False, "No milk.")[1]["content"].endswith("No milk.")
    assert build_messages(image, False, "No milk.")[1]["content"][-1]["text"].endswith("No milk.")
    assert build_messages(text, False, " ") == build_messages(text, False)


def test_warning_mentions_instructions_that_leave_items_out():
    from t2l.extract import sanity_warnings

    o = normalize(order([item("Milk", total=2.0)], subtotal=5.0))
    assert "please double-check" in sanity_warnings(o)[0]
    assert "Your instructions" in sanity_warnings({**o, "has_instructions": True})[0]
    assert "has_instructions" not in render({**o, "has_instructions": True}, {"style": "json"})


def test_tax_class_is_not_a_note():
    o = normalize(order([{**item("A"), "note": n} for n in ("B", "[A]", "7%", "-20%", "refunded")]))
    assert [i["note"] for i in o["items"]] == [None, None, None, "-20%", "refunded"]


def test_spreadsheet_formulas_stay_text():
    o = normalize(order([{**item('=HYPERLINK("https://evil.example","Milk")', total=2.0), "note": "-20%"}]))
    line = render(o, {"style": "tsv"}).splitlines()[1]
    assert "'=HYPERLINK" in line and "'-20%" in line and "\t2.00\t" in line
    assert "'" not in render(o, {"style": "bullets"})


def test_us_dates():
    for given, iso in (("11/20/2026", "2026-11-20"), ("20/11/2026", "2026-11-20"), ("05/06/2026", "2026-06-05")):
        assert normalize({**order([item("A")]), "order_date": given})["order_date"] == iso


def test_long_runs_of_spaces_are_fast():
    t0 = time.perf_counter()
    assert inputs.html_to_text("<td>Milk</td>" + " " * 300_000 + "<td>2</td>") == "Milk | 2"
    assert time.perf_counter() - t0 < 3


def _nest(n: int) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = "Order"
    msg.set_content("2 x Milk")
    for i in range(n):
        outer = EmailMessage()
        outer["Subject"] = f"Fwd {i}"
        outer.set_content("See attached.")
        outer.add_alternative("<p>See attached.</p>", subtype="html")
        outer.add_attachment(msg)
        msg = outer
    return bytes(msg)


def test_forwarded_emails_are_read():
    prep = inputs.Prepared()
    inputs.add_email(prep, _nest(2), "mail")
    assert "2 x Milk" in prep.text and prep.text.count("See attached.") == 2 and not prep.warnings
    prep = inputs.Prepared()
    inputs.add_email(prep, _nest(12), "mail")
    assert "2 x Milk" not in prep.text and "nested" in prep.warnings[0]


def test_env_file_written_by_old_powershell(tmp_path, monkeypatch):
    from t2l.config import load_dotenv

    monkeypatch.delenv("T2L_TEST_VALUE", raising=False)
    (tmp_path / ".env").write_text("T2L_TEST_VALUE=ok\r\n", encoding="utf-16")
    load_dotenv(tmp_path / ".env")
    assert os.environ.pop("T2L_TEST_VALUE") == "ok"


def test_email_attached_as_an_ordinary_file():
    msg = EmailMessage()
    msg["Subject"] = "Fwd"
    msg.set_content("See attached.")
    msg.add_attachment(_nest(0), maintype="application", subtype="octet-stream", filename="order.eml")
    prep = inputs.Prepared()
    inputs.add_email(prep, bytes(msg), "mail")
    assert "2 x Milk" in prep.text


def test_sizes_are_compared_as_numbers():
    def size(given, printed):
        return normalize(order([item("Milk", size=given)]), source_text=printed)["items"][0]["package_size"]

    assert size("1.5 l", "Milch 1,50 l") == "1.5 l"
    assert size("0,50 l", "Milch 0.5 l") == "0,50 l"
    assert size("500 g", "Milk 1500 g, 20.11.500") is None


def test_total_without_fees_does_not_hide_a_wrong_subtotal():
    o = normalize(order([item("A", total=12.0)], subtotal=10.0, total=12.0))
    assert "subtotal is 10.00" in sanity_warnings(o)[0]


def test_repeated_lines_are_kept():
    assert inputs.tidy_text("MILK  1.50\nMILK 1.50\n\n\nBREAD 2.00") == "MILK 1.50\nMILK 1.50\n\nBREAD 2.00"


def test_items_left_out_on_purpose_do_not_change_other_prices():
    left = order([item("Milk", qty=2, unit=2.0, total=4.0)], subtotal=8.0)
    o = normalize(left, fix_prices=False)
    assert o["items"][0]["total_price"] == 4.0 and "subtotal is 8.00" in sanity_warnings(o)[0]


def test_converted_sizes_are_kept():
    def size(given, printed):
        return normalize(order([item("Rice", size=given)]), source_text=printed)["items"][0]["package_size"]

    assert size("1000 g", "Rice 1 kg") == "1000 g"
    assert size("6 x 330 ml", "Cola 6 x 0,33 l") == "6 x 330 ml"
    assert size("0.5 kg", "Rice 500g") == "0.5 kg"
    assert size("0.5 g", "Safran 500 mg") == "0.5 g"
    assert size("1000 g", "1 x Rice 2 kg") is None
    assert size("1000 ml", "Rice 1 kg") is None


def test_escaped_english_placeholder_needs_no_english_names():
    def needs(template):
        return FormatOptions(style="custom", template=template).needs_english

    assert needs("{name} [({english})]") and needs(r"\\{english}") and not needs(r"\{english}: {name}")
