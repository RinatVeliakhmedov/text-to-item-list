"""Turn raw inputs (pasted text, HTML, .eml, PDF, images) into clean text + images for the LLM."""

from __future__ import annotations

import email
import email.policy
import io
import json
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment

IMAGE_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

_ZERO_WIDTH = re.compile(r"[​-‏  ⁠﻿­͏]")
_EMAIL_HEADER = re.compile(r"^(From|To|Subject|Date|MIME-Version|Received|Return-Path|Message-ID|Delivered-To):", re.I | re.M)
_HTML_HINT = re.compile(r"<\s*(html|body|table|div|span|td|tr|p|br|li|ul|img|a)\b[^>]*>", re.I)


@dataclass
class Prepared:
    """What gets sent to the model."""

    text: str = ""
    images: list[tuple[str, bytes]] = field(default_factory=list)  # (mime, data)
    sources: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_text(self, label: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.sources.append(label)
        self.text = f"{self.text}\n\n----- {label} -----\n{text}" if self.text else text

    @property
    def empty(self) -> bool:
        return not self.text.strip() and not self.images


# ---------------------------------------------------------------- decoding helpers


def decode_bytes(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def sniff_image(data: bytes) -> str | None:
    for magic, mime in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] == b"BM":
        return "image/bmp"
    return None


def looks_like_email(text: str) -> bool:
    head = text[:4000]
    return len(_EMAIL_HEADER.findall(head)) >= 3


def looks_like_html(text: str) -> bool:
    return len(_HTML_HINT.findall(text[:20000])) >= 3


def tidy_text(text: str) -> str:
    """Normalise whitespace and collapse empty lines. Repeated lines stay: a receipt prints one per scanned item."""
    text = _ZERO_WIDTH.sub("", text).replace(" ", " ").replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(line)
    return "\n".join(out).strip()


# ---------------------------------------------------------------- HTML


_BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "tbody", "thead", "section", "article",
    "header", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "dl", "hr", "center",
}  # fmt: skip


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()

    # Client-rendered pages keep their data in JSON script tags; keep those for later.
    json_blobs: list[str] = []
    for s in soup.find_all("script"):
        t = (s.get("type") or "").lower()
        if "json" in t and s.string and len(s.string) < 400_000:
            json_blobs.append(s.string)
    for tag in soup(["script", "style", "noscript", "svg", "head", "template", "iframe", "button", "input", "select"]):
        tag.decompose()
    # Hidden elements (email pre-headers, tracking blocks).
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|max-height\s*:\s*0", re.I)):
        tag.decompose()
    # Product images often carry the product name only in alt text.
    for img in soup.find_all("img"):
        alt = (img.get("alt") or "").strip()
        img.replace_with(f" [image: {alt}] " if len(alt) > 2 else " ")
    # Table cells -> " | " separated, rows/blocks -> newlines.
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" | ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = soup.get_text()
    lines = []
    for line in text.split("\n"):
        # Collapse spaces first: on a very long run of them, the regex alone would take forever.
        line = re.sub(r"(\s*\|\s*)+", " | ", " ".join(line.split())).strip(" |")
        lines.append(line)
    text = tidy_text("\n".join(lines))

    if len(text) < 300 and json_blobs:
        text += "\n\n[embedded page data]\n" + _compact_json_blobs(json_blobs)
    return text


def _compact_json_blobs(blobs: list[str], limit: int = 40000) -> str:
    out = []
    for b in blobs:
        try:
            out.append(json.dumps(json.loads(b), ensure_ascii=False, separators=(",", ":")))
        except ValueError:
            out.append(b.strip())
    return "\n".join(out)[:limit]


# ---------------------------------------------------------------- PDF


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text(extraction_mode="layout") or "")
        except Exception:  # layout mode can fail on odd PDFs
            pages.append(page.extract_text() or "")
    return tidy_text("\n\n".join(pages))


# ---------------------------------------------------------------- Email


MAX_EMAIL_DEPTH = 5  # emails attached to emails


def add_email(prep: Prepared, data: bytes, label: str) -> None:
    try:
        _add_message(prep, email.message_from_bytes(data, policy=email.policy.default), label)
    except RecursionError:
        prep.warnings.append(f"Could not read {label}: too many nested emails.")


def _add_message(prep: Prepared, msg, label: str, depth: int = 1) -> None:
    header_lines = [f"{h}: {msg[h]}" for h in ("From", "Subject", "Date") if msg[h]]

    html_body = None
    text_body = None
    attachments: list[tuple[str, str, bytes]] = []
    attached_emails = []
    todo = [msg]
    while todo:  # like msg.walk(), but without mixing attached emails into this one
        part = todo.pop(0)
        ctype = part.get_content_type()
        if part.is_multipart():
            if ctype == "message/rfc822" and part is not msg:
                attached_emails += part.get_payload()
            else:
                todo[:0] = part.get_payload()
            continue
        disp = part.get_content_disposition()
        filename = part.get_filename() or ""
        if disp == "attachment" or (filename and not ctype.startswith("text/")):
            payload = part.get_payload(decode=True) or b""
            attachments.append((filename or ctype, ctype, payload))
            continue
        if ctype == "text/html" and html_body is None:
            html_body = _part_text(part)
        elif ctype == "text/plain" and text_body is None:
            text_body = _part_text(part)

    if html_body:
        body = html_to_text(html_body)
    elif text_body:
        body = html_to_text(text_body) if looks_like_html(text_body) else tidy_text(text_body)
    else:
        body = ""
    prep.add_text(label, "\n".join(header_lines) + "\n\n" + body)

    for name, ctype, payload in attachments:
        if ctype == "application/pdf" or name.lower().endswith(".pdf"):
            _add_pdf(prep, payload, f"{label} / attachment {name}")
        elif name.lower().endswith(".eml"):  # an email sent as an ordinary file
            attached_emails.append(email.message_from_bytes(payload, policy=email.policy.default))
        # Inline images in emails are mostly logos/product thumbnails; skip them.
    for attached in attached_emails:
        if depth >= MAX_EMAIL_DEPTH:
            prep.warnings.append(f"Skipped an email attached to {label}: too many nested emails.")
            break
        _add_message(prep, attached, f"{label} / attached email", depth + 1)


def _part_text(part) -> str:
    try:
        return part.get_content()
    except (LookupError, UnicodeDecodeError):
        return decode_bytes(part.get_payload(decode=True) or b"")


def _add_pdf(prep: Prepared, data: bytes, label: str) -> None:
    try:
        text = pdf_to_text(data)
    except Exception as e:  # noqa: BLE001
        prep.warnings.append(f"Could not read PDF {label}: {e}")
        return
    if text.strip():
        prep.add_text(label, text)
    else:
        prep.warnings.append(f"PDF {label} has no extractable text (scanned?). Try a screenshot of it instead.")


# ---------------------------------------------------------------- public API


def add_text_input(prep: Prepared, text: str, label: str = "pasted text") -> None:
    """Pasted/typed text, which may itself be HTML or a raw email."""
    if looks_like_email(text):
        add_email(prep, text.encode("utf-8"), label)
    elif looks_like_html(text):
        prep.add_text(label, html_to_text(text))
    else:
        prep.add_text(label, tidy_text(text))


def add_file(prep: Prepared, name: str, data: bytes, mime: str | None = None) -> None:
    ext = Path(name).suffix.lower()
    mime = (mime or mimetypes.guess_type(name)[0] or "").lower()
    img = sniff_image(data)
    if img or ext in IMAGE_EXTS or mime.startswith("image/"):
        prep.images.append((img or mime or "image/png", data))
        prep.sources.append(f"image {name}")
    elif data[:5] == b"%PDF-" or ext == ".pdf" or mime == "application/pdf":
        _add_pdf(prep, data, name)
    elif ext in {".eml", ".mht", ".mhtml"} or mime == "message/rfc822":
        add_email(prep, data, name)
    elif ext in {".html", ".htm", ".xhtml"} or mime == "text/html":
        prep.add_text(name, html_to_text(decode_bytes(data)))
    else:
        add_text_input(prep, decode_bytes(data), name)


def finalize(prep: Prepared, max_chars: int) -> Prepared:
    if len(prep.text) > max_chars:
        prep.warnings.append(
            f"Input was {len(prep.text):,} characters after cleanup; only the first {max_chars:,} were used."
        )
        prep.text = prep.text[:max_chars]
    return prep
