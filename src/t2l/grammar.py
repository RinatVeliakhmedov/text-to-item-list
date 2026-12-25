"""JSON schema -> llama.cpp GBNF grammar that only allows compact JSON (no whitespace).

llama.cpp's built-in schema support allows indentation and newlines, and models use them: a pretty-printed
order costs ~40% more output tokens than the same JSON written compactly, and output tokens are almost all of
the local model's time. Supports the subset ORDER_SCHEMA uses: objects with fixed, all-required properties
(emitted in schema order), arrays, nullable unions, strings, numbers, integers, booleans.
"""

from __future__ import annotations

import json
import re

_PRIMITIVES = {
    # Bounded lengths keep a confused model from looping forever inside one value.
    "string": r'"\"" char{0,300} "\""',
    "number": r'"-"? [0-9]{1,9} ("." [0-9]{1,6})?',
    "integer": r'"-"? [0-9]{1,9}',
    "boolean": r'"true" | "false"',
    "null": r'"null"',
}
_CHAR_RULE = r'char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})'


def schema_to_gbnf(schema: dict) -> str:
    rules: dict[str, str] = {}

    def lit(s: str) -> str:
        return json.dumps(s)  # a JSON string literal is also a valid GBNF string literal for our inputs

    def visit(node: dict, name: str) -> str:
        """Return a GBNF expression for `node`, adding helper rules named after `name`."""
        types = node.get("type")
        if isinstance(types, list):
            alts = [visit({**node, "type": t}, f"{name}-{t}") for t in types]
            return "(" + " | ".join(alts) + ")"
        if "enum" in node:
            return "(" + " | ".join(lit(json.dumps(v)) for v in node["enum"]) + ")"
        if types == "object":
            props = node.get("properties", {})
            parts = []
            for i, (key, sub) in enumerate(props.items()):
                parts.append(lit((", " if i else "") + json.dumps(key) + ": "))
                parts.append(visit(sub, f"{name}-{_slug(key)}"))
            rules[name] = '"{" ' + " ".join(parts) + ' "}"'
            return name
        if types == "array":
            item = visit(node.get("items", {}), f"{name}-item")
            rules[name] = f'"[" ({item} (", " {item})*)? "]"'
            return name
        if types in _PRIMITIVES:
            return "(" + _PRIMITIVES[types] + ")"
        raise ValueError(f"unsupported schema node: {node}")

    rules["root"] = visit(schema, "order")
    lines = [f"{k} ::= {v}" for k, v in rules.items()] + [_CHAR_RULE]
    return "\n".join(lines) + "\n"


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-") or "x"
