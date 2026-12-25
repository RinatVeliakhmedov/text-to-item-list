"""Generate binary-ish samples (.eml with PDF attachment, standalone PDF). Run: uv run python tests/make_samples.py"""

from email.message import EmailMessage
from pathlib import Path

HERE = Path(__file__).parent / "samples"


def minimal_pdf(lines: list[str]) -> bytes:
    """A valid one-page PDF with Helvetica text lines (WinAnsi encoding, so umlauts work)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    y = 800
    ops = ["BT", "/F1 11 Tf"]
    for line in lines:
        ops.append(f"1 0 0 1 50 {y} Tm ({esc(line)}) Tj")
        y -= 16
    ops.append("ET")
    stream = "\n".join(ops).encode("cp1252")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


INVOICE = [
    "Kiezkorb - Rechnung",
    "Rechnungsnummer: FL-2026-884213          Rechnungsdatum: 21.11.2026",
    "Kunde: Alex Beispiel, Beispielstraße 12, 10115 Berlin",
    "",
    "Pos  Artikel                                      Menge   Einzelpreis   Gesamt",
    "1    Oatly Haferdrink Barista Edition 1 l           2        2,49 €      4,98 €",
    "2    Kerrygold Original Irische Butter 250 g        1        3,29 €      3,29 €",
    "3    Dr. Oetker Ristorante Pizza Mozzarella 335 g   2        3,49 €      6,98 €",
    "",
    "Zwischensumme                                                       15,25 €",
    "Liefergebühr                                                         2,99 €",
    "Rechnungsbetrag (inkl. 7% MwSt.)                                    18,24 €",
]

EML_HTML = """<html><body style="font-family:Arial">
<h2>Deine Bestellung ist unterwegs! &#128690;</h2>
<p>Bestellung <b>DE-55120981</b> vom 23.11.2026</p>
<table cellpadding="5">
<tr><th>Artikel</th><th>Menge</th><th>Preis</th></tr>
<tr><td>Rügenwalder Mühle Veganer Schinken Spicker Klassisch, 80 g</td><td>1</td><td>2,29 €</td></tr>
<tr><td>Harry Toastbrötchen, 6 Stück</td><td>1</td><td>1,89 €</td></tr>
<tr><td>Mövenpick Feinjoghurt Erdbeere, 150 g</td><td>4</td><td>3,16 €</td></tr>
<tr><td>Rispentomaten, 500 g</td><td>1</td><td>2,49 €</td></tr>
<tr><td>Salatgurke, 1 Stück</td><td>2</td><td>1,38 €</td></tr>
<tr><td>Ehrmann High Protein Pudding Schoko, 200 g</td><td>3</td><td>3,87 €</td></tr>
<tr><td>Servicegebühr</td><td></td><td>0,99 €</td></tr>
<tr><td><b>Gesamt</b></td><td></td><td><b>16,07 €</b></td></tr>
</table>
<p>Deine Rechnung zur letzten Bestellung findest du im Anhang.</p>
<p style="color:#999;font-size:11px">Kiezkorb, Berlin. Abmelden.</p>
</body></html>"""

EML_TEXT = """Deine Bestellung ist unterwegs!
Bestellung DE-55120981 vom 23.11.2026
(Bitte HTML-Ansicht verwenden.)
"""


def main() -> None:
    HERE.mkdir(exist_ok=True)
    (HERE / "invoice.pdf").write_bytes(minimal_pdf(INVOICE))

    msg = EmailMessage()
    msg["From"] = "Kiezkorb <noreply@example.invalid>"
    msg["To"] = "alex@example.invalid"
    msg["Subject"] = "Deine Bestellung DE-55120981 ist unterwegs"
    msg["Date"] = "Mon, 23 Nov 2026 17:45:10 +0100"
    msg.set_content(EML_TEXT, cte="quoted-printable")
    msg.add_alternative(EML_HTML, subtype="html", cte="quoted-printable")
    (HERE / "shipped_email.eml").write_bytes(bytes(msg))

    # Same email, but with the invoice PDF of the *previous* order attached (tests attachment parsing).
    msg2 = EmailMessage()
    for h in ("From", "To", "Date"):
        msg2[h] = msg[h]
    msg2["Subject"] = "Deine Rechnung FL-2026-884213"
    msg2.set_content("Hallo Alex,\nim Anhang findest du deine Rechnung.\nDein Kiezkorb Team\n")
    msg2.add_attachment(minimal_pdf(INVOICE), maintype="application", subtype="pdf", filename="Rechnung_FL-2026-884213.pdf")
    (HERE / "invoice_email.eml").write_bytes(bytes(msg2))
    print("samples written to", HERE)


if __name__ == "__main__":
    main()
