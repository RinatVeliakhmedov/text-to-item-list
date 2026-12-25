# Text to Item List

Turns messy order confirmations into a clean list you can paste anywhere. Give it copied text or web pages, emails,
PDFs, screenshots or photos of receipts. It runs on your own computer with a small local AI model, or uses a cloud
model through [OpenRouter](https://openrouter.ai) for about $0.0002 per order.

![A copied order page on the left, the finished item list on the right](docs/desktop.png)

- **Your format:** bullets, numbers, Markdown table, CSV, TSV, JSON, or [your own template](#your-own-format).
- **Fix before copying:** change quantities, names, sizes and prices, or remove items.
- **Checks itself:** warns when the item prices don't add up to the order's subtotal.
- **English names** for foreign products, if you want them.
- **On your phone:** share a screenshot to it, or take a photo of a receipt.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/RinatVeliakhmedov/text-to-item-list.git
cd text-to-item-list
uv run t2l
```

This opens http://127.0.0.1:8765. On Windows you can also double-click `start.cmd`. Paste an order, or drop a file
or screenshot on the page, and press **Ctrl+Enter**.

The first run downloads [llama.cpp](https://github.com/ggml-org/llama.cpp) and a 3.4 GB model into `.runtime/`
inside this folder. Nothing else is installed on your system. A graphics card with about 4 GB of free memory makes
it fast (2–5 seconds per order); without one, expect half a minute to a few minutes.

**No graphics card?** Use OpenRouter instead. Copy `.env.example` to `.env` and set:

```ini
T2L_BACKEND=openrouter
OPENROUTER_KEY=sk-or-...
OPENROUTER_MODEL=qwen/qwen4-35b-a3b
OPENROUTER_FALLBACK_MODELS=deepseek/deepseek-v4.1-flash-1214,openrouter/free
```

Your orders are then sent to OpenRouter and the company running the model. There are free models too, but they are
often busy: see [Models](docs/models.md).

Tested on Windows and Linux. macOS should work, but nobody has tried it yet.

## Your own format

Choose **Your own…** in the format menu, or use `--template` on the command line. The template describes one item:

| Template | Result |
|---|---|
| `- {qty} × {name}[, {size}][ — {price}]` | `- 2 × Oat milk, 1 l — 4.58 €` |
| `- [ ] {name}[ ({size})] x{qty}` | `- [ ] Oat milk (1 l) x2` |
| `{date};{store};{name};{qty}` | `2026-11-20;Kiezkorb;Oat milk;2` |

- Values: `{qty}`, `{name}`, `{size}`, `{price}`, `{unit_price}`, `{note}`, `{original}`, `{english}`, `{n}` (item
  number), `{store}`, `{date}`, `{order}` (order number).
- A `[part in brackets]` is left out when a value in it is missing. Brackets without a value, like the checkbox
  above, are kept as they are.
- `\n` starts a new line, `\t` is a tab, and `\[` is always a bracket.

To change *what* is extracted, add your own instructions in **Settings**, for example "Leave out pet food".

## On your phone

[Run it on a server](#on-a-server) and open its HTTPS address on the phone.

<img src="docs/phone.png" alt="The phone page: a shared screenshot and its list, and the item editor" width="560">

On Android, install the page from Chrome's menu (**Add to Home screen**, then **Install**). It then appears in the
share menu, so you can share a screenshot, photo, PDF or text straight to it. iPhones can't share to web apps, but
everything else works there. Photos are normally made smaller on the phone before they are sent, which also
removes their location.

## Command line

```sh
uv run t2l x order.eml                        # bullet list
uv run t2l x -c --copy                        # read the clipboard, copy the list back
uv run t2l x page.html -f table -n both       # Markdown table, original and English names
uv run t2l x receipt.pdf --template "{qty}x {name}"
uv run t2l x photo.jpg -b openrouter --instructions "Leave out pet food"
```

`uv run t2l x --help` lists all options. The local model is loaded for each call unless the web page is open or you
pass `--keep-server` (stop it later with `uv run t2l llm stop`).

## On a server

```sh
echo "OPENROUTER_KEY=sk-or-..." > .env
docker compose up -d --build
```

This serves the page on http://localhost:8765, using OpenRouter only.

To use a local model, run [llama.cpp's server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
yourself and tell the container where it is. No OpenRouter key is needed then:

```ini
T2L_WEB_BACKENDS=local
LOCAL_LLM_URL=http://host.docker.internal:8080
```

`host.docker.internal` is the machine that runs Docker. On Linux, start `llama-server` with `--host` set to an address
the container can reach, because by default it only answers on 127.0.0.1.

> [!WARNING]
> **There is no login.** Whoever can open the page can spend your OpenRouter credit. Keep it on a network you trust,
> such as a [Tailscale](https://tailscale.com) tailnet, never on the open internet, and set a credit limit on the key.

By default only the server itself can connect. Put a proxy such as `tailscale serve` in front, or set `T2L_BIND=0.0.0.0`
in `.env` to open the port to your network. Add every name you open it under to `T2L_ALLOWED_HOSTS`. Use HTTPS
(`tailscale serve` does this for you), because browsers allow the Paste button and installing the app only on HTTPS
pages and localhost.

## Settings

Everything is optional and lives in `.env`: see [.env.example](.env.example) for the full list with explanations. The
web page's **Settings** override the models and instructions for that browser.

## More

- [Models](docs/models.md): test results, free models, and how to pick one
- [How it works](docs/how-it-works.md), and how to develop and test it

[MIT license](LICENSE). llama.cpp and the models are downloaded separately and have their own licenses. The shop and the orders in the examples are made up.
