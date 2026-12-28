"""Static AST/token zero-gradient purity checker for Weight-Space Programming scripts."""
from __future__ import annotations

import io
import json
import re
import sys
import tokenize
from pathlib import Path

FORBIDDEN_PATTERNS = [
    (r"\bimport\s+torch\b|\bfrom\s+torch\b", "torch"),
    (r"\bimport\s+jax\b|\bfrom\s+jax\b", "jax"),
    (r"\bimport\s+optuna\b|\bimport\s+cma\b|\bscipy\.optimize\b", "optimizer"),
    (r"\.backward\s*\(|\bgradient\b|\badam\b|\bsgd\b|\bbackprop\b", "gradient_keyword"),
]


def strip_comments_and_docstrings(src: str) -> str:
    out: list[str] = []
    prev_toktype = tokenize.INDENT
    try:
        for toktype, tokstr, _, _, _ in tokenize.generate_tokens(io.StringIO(src).readline):
            if toktype == tokenize.COMMENT:
                continue
            if toktype == tokenize.STRING and prev_toktype in (tokenize.INDENT, tokenize.NEWLINE, tokenize.NL):
                continue
            out.append(tokstr)
            prev_toktype = toktype
        return " ".join(out)
    except tokenize.TokenError:
        return src


def audit_directory(directory: Path) -> dict:
    scripts = sorted(directory.glob("*.py")) if directory.is_dir() else []
    hits = []
    for sc in scripts:
        code = strip_comments_and_docstrings(sc.read_text(encoding="utf-8", errors="replace"))
        for pat, label in FORBIDDEN_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                hits.append({"file": sc.name, "rule": label})
    return {"scripts": [s.name for s in scripts], "hits": hits, "clean": len(hits) == 0}


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace")
    res = audit_directory(target)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["clean"] else 1)
