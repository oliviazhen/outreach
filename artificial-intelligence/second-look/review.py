"""The reviewer: checks one AI answer against its source report, using ordinary code and no AI.

    review(answer, report_text)  ->  figures not found in the report, sums that don't work, and what they should be
"""
import ast
import operator as op
import re

NUM = re.compile(r"(?<![\w.,])\$?\(?-?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])\$?-?\$?\d*\.?\d+(?![\w]*-[A-Z])")
SCALE = {"thousand": 1e3, "million": 1e6, "mm": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12}
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: lambda a, b: a ** b if abs(b) < 10 and abs(a) < 1e12 else 1 / 0, ast.USub: op.neg, ast.UAdd: op.pos}


def calculate(text: str):
    """Work out a sum such as 365 * (1587 + 1174) / 2 safely. None if it isn't a plain sum."""
    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.operand))
        raise ValueError
    try:
        return go(ast.parse(text.strip(), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError, MemoryError, RecursionError):
        return None


def tidy(line: str) -> str:
    s = line.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-").replace("\\times", "*").replace("≈", "=").replace("^", "**").replace("~", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"(?<=[\d)\s])x(?=[\s(\d])", "*", s)
    s = re.sub(r"\$|USD|\*\*(?!\s*\d)", "", s)
    return re.sub(r"(?<=[\d)])\s*(million|billion|thousand|trillion|days|times|mn|bn|m|b)\b", lambda m: " ", s, flags=re.I)


def sums(answer: str) -> list:
    """Every 'this = that' in the answer where the left side is a sum."""
    out, carry = [], ""
    for line in answer.split("\n"):
        parts = tidy(line).split("=")
        if not parts[0].strip() and carry:
            parts[0] = carry
        for left, right in zip(parts, parts[1:]):
            a = re.search(r"[\d.(][\d.\s+\-*/()%]*$", left.rstrip(" :"))
            b = re.match(r"\s*(-?\(?\d[\d.]*\)?)\s*(%?)(?!\s*%?\s*[\d.*/+(^-])", right)
            if not a or not b:
                continue
            expr = a.group(0).replace("%", "").strip()
            while expr and expr.count(")") < expr.count("("):
                expr = expr[expr.index("(") + 1:] if expr.startswith("(") else expr[re.search(r"\(", expr).start() + 1:]
            while expr.count(")") > expr.count("(") and expr.endswith(")"):
                expr = expr[:-1].strip()
            if len(re.findall(r"\d+\.?\d*", expr)) < 2 or not re.search(r"[+\-*/]", expr):
                continue
            if all(1900 <= float(n) <= 2100 for n in re.findall(r"\d+\.?\d*", expr)[:-1]):
                continue                                                     # years, not a sum
            true, said = calculate(expr), float(b.group(1).strip("()").rstrip("."))
            if true is None:
                continue
            decimals = len(b.group(1).rstrip(".)").split(".")[1]) if "." in b.group(1).rstrip(".)") else 0
            tries = [true, true * 100, true / 100, true * 1000, true / 1000]
            near = min(tries, key=lambda t: abs(abs(t) - abs(said)))
            fine = abs(abs(near) - abs(said)) <= max(1.01 * 10 ** -decimals, 0.01 * abs(near))
            should = near if 0.2 < abs(near) / max(abs(said), 1e-9) < 5 else (true * 100 if b.group(2) and abs(true) < 1.5 else true)
            out.append({"sum": re.sub(r"\s+", " ", expr), "said": b.group(1).strip("()").rstrip(".") + b.group(2), "ok": fine, "should": round(should, max(decimals, 2))})
        carry = parts[-1] if re.search(r"[+\-*/]", parts[-1]) and "=" not in parts[-1] else ""
    return out


def figures(text: str) -> list:
    """Figures in a text as (as written, value, size word, is a percentage). Years, dates and list numbers are left out."""
    out = []
    for m in re.finditer(r"(?<![\w.,/])(-?\$?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\$?-?\d+(?:\.\d+)?)(?![\d,]*\d)(\s*%|\s*(?:million|billion|thousand|trillion|bn)\b)?", text, flags=re.I):
        raw, after = m.group(1), (m.group(2) or "").strip().lower()
        v = abs(float(re.sub(r"[$,]", "", raw)))
        before, nxt = text[max(0, m.start() - 12):m.start()], text[m.end():m.end() + 3]
        if ("," not in raw and "$" not in raw and not after and v == int(v) and (1900 <= v <= 2100 or v < 32)) or re.search(r"(FY|Q|Item|Note|Form|Step)\s*$", before, re.I) or re.match(r"-[A-Z]|\)|\.\s", nxt) and v < 32 and v == int(v):
            continue
        out.append((m.group(0).strip(), v, SCALE.get(after, 1.0), after == "%"))
    return out


class Report:
    """A report's figures, by page."""

    def __init__(self, text: str):
        self.values = {}
        for page, t in enumerate(text.split("\f"), 1):
            for s in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", t):
                self.values.setdefault(round(float(s.replace(",", "")), 4), page)

    def find(self, value: float, scale: float):
        """The first page showing this figure, allowing for thousands, millions and billions."""
        tries = [value] + ([value * scale / k for k in (1, 1e3, 1e6, 1e9)] if scale > 1 else [])
        for t in tries:
            if round(t, 4) in self.values:
                return self.values[round(t, 4)]
        return None


def review(answer: str, report: Report) -> dict:
    s = sums(answer)
    results = [abs(float(x["said"].strip("%"))) for x in s]
    figs = []
    for raw, v, scale, pct in figures(answer):
        page = report.find(v, scale)
        worked = any(abs(v - r) < 1e-9 for r in results)
        figs.append({"figure": raw, "page": page, "worked_out": worked and page is None, "percent": pct})
    return {"sums": s, "figures": figs}
