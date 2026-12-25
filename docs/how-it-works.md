# How it works

1. `inputs.py` turns any input into compact text. It strips scripts, styles, hidden email text and tracking, keeps
   table rows as `cell | cell | cell`, uses image descriptions, decodes emails (HTML part first, plus PDF
   attachments) and extracts text from PDFs. Images go to the model as they are.
2. `extract.py` asks the model for JSON that matches a strict schema: store, date, order number, subtotal, total, and
   items with name, quantity, package size, unit price, line total and note. English names are only requested when they
   are shown, because they take longer. It then fixes common mistakes of small models:
   - the package size or quantity repeated in the name
   - weighed goods, and receipt lines like `2 Stk x 0,99` that the model missed
   - unit price and line total swapped, but only when the order's total confirms it
3. `formatting.py` turns the result into text. Changing the format or editing items never calls the model again,
   except to fetch English names the first time.

For the local model, `llama_runtime.py` downloads and runs llama.cpp, and `grammar.py` turns the schema into a grammar
that only allows one-line JSON. Nearly all of the time goes into writing the answer, and nicely indented JSON needs
about 1.5× as many tokens.

The web page is one HTML file without a build step (`static/index.html`), served by Python's standard library
(`server.py`). When it listens on a network, the server refuses unknown host names, requests from other sites, large
uploads, other local models or addresses, and paid models other than the tested ones and those you configured.

## Development

```sh
uv run pytest                              # unit tests, no model needed
uv run python tests/make_samples.py        # regenerate the .eml and .pdf samples
uv run python tests/eval_models.py --backend local --model ggml-org/gemma-4-E2B-it-GGUF:Q4_0 --show
uv run python tests/eval_models.py --backend openrouter --model qwen/qwen4-35b-a3b
uv run t2l x tests/samples/order_email.html --raw  # the cleaned text a model would get
```

`tests/samples/` holds made-up orders with their right answers in `*.expected.json`. To try your own orders, put them
in a folder outside the repository: they contain your name and address.
