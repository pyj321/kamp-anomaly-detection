"""reports/report.md를 reports/report.pdf로 그린다.

    python scripts/make_report_pdf.py      (= make report-pdf)

이 보고서 하나의 구조(제목·절·표·그림·코드블록·목록)에 맞춘 전용 렌더러다 —
임의의 마크다운을 다 지원하진 않는다. 외부 변환기(pandoc 등)를 새로 설치하지
않고, 이미 쓰고 있는 matplotlib(PDF 벡터 출력, 한글 폰트 서브셋 임베드)와
mistune(마크다운 파서)만으로 만든다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
matplotlib.rcParams["font.family"] = "Apple SD Gothic Neo"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402
from PIL import Image  # noqa: E402
import mistune  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kamp_ad.config import REPORTS_DIR, ROOT  # noqa: E402

FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
FONT_FACE = {"regular": 0, "bold": 6}
MONO_FONT_CANDIDATES = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Monaco.ttf"]

PAGE_W, PAGE_H = 8.27, 11.69  # A4, inches
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 0.85, 0.85, 0.9
CONTENT_W_IN = PAGE_W - 2 * MARGIN_X
CONTENT_W_PT = CONTENT_W_IN * 72

INK = "#1a1d21"
MUTED = "#6b7078"
ACCENT = "#1f5fae"
RULE = "#d7dade"
CODE_BG = "#f1f2f4"
CODE_FG = "#862f2f"

BODY_SIZE = 10.3
H1_SIZE = 20
H2_SIZE = 14.5
H3_SIZE = 12
TABLE_SIZE = 8.8
CODE_SIZE = 8.8
QUOTE_SIZE = 9.8
LEADING = 1.48


def _mono_font_path() -> str:
    for p in MONO_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return FONT_PATH


MONO_PATH = _mono_font_path()
MONO_FP = FontProperties(fname=MONO_PATH)
REGULAR_FP = FontProperties(family="Apple SD Gothic Neo", weight="normal")
BOLD_FP = FontProperties(family="Apple SD Gothic Neo", weight="bold")


class _Metrics:
    """fontTools로 글자폭을 분석적으로 잰다(래스터화 없음) — PDF는 벡터 글리프 폭을
    그대로 쓰므로, matplotlib의 래스터(Agg) 측정은 작은 글자 크기에서 힌팅 때문에
    실제보다 좁게 나오는 경우가 있어 폰트 자체의 hmtx 표로 직접 계산한다."""

    def __init__(self, path: str, index: int = 0) -> None:
        font = TTFont(path, fontNumber=index, lazy=True)
        self.upm = font["head"].unitsPerEm
        self.cmap = font.getBestCmap()
        self.hmtx = font["hmtx"]
        self.space_aw = self._advance(" ")

    def _advance(self, ch: str) -> int:
        gname = self.cmap.get(ord(ch))
        if gname is None:
            return self.space_aw if hasattr(self, "space_aw") else self.upm // 2
        return self.hmtx[gname][0]

    def width(self, text: str, size_pt: float) -> float:
        total = sum(self._advance(ch) for ch in text)
        return total / self.upm * size_pt


_METRICS = {
    "regular": _Metrics(FONT_PATH, FONT_FACE["regular"]),
    "bold": _Metrics(FONT_PATH, FONT_FACE["bold"]),
    "code": _Metrics(MONO_PATH, 0),
}


def _font_props(style: str) -> FontProperties:
    if style == "code":
        return MONO_FP
    if style == "bold":
        return BOLD_FP
    return REGULAR_FP


def sanitize(text: str) -> str:
    """Apple SD Gothic Neo·Menlo에 없는 글리프(유니코드 마이너스 등)를 안전한 문자로 바꾼다."""
    return text.replace("−", "-").replace(" ", " ")


def code_segments(text: str) -> list[tuple[str, bool]]:
    """코드 스팬 안에 한글이 섞여 있으면(예: `오토인코더`) 구간별로 폰트를 바꿔 그릴 수 있게 나눈다."""
    segs: list[tuple[str, bool]] = []
    cur, cur_hangul = "", None
    for ch in text:
        is_hangul = "가" <= ch <= "힣" or "㄰" <= ch <= "㆏"
        if cur_hangul is None or is_hangul == cur_hangul:
            cur += ch
        else:
            segs.append((cur, cur_hangul))
            cur = ch
        cur_hangul = is_hangul
    if cur:
        segs.append((cur, cur_hangul))
    return segs


def measure(text: str, style: str, size_pt: float) -> float:
    """문자열의 렌더 폭을 포인트 단위로 잰다(폰트 hmtx 표 기반 — PDF 벡터 출력과 정확히 맞는다)."""
    if not text:
        return 0.0
    text = sanitize(text)
    if style == "code":
        total = 0.0
        for seg, is_hangul in code_segments(text):
            total += _METRICS["regular" if is_hangul else "code"].width(seg, size_pt)
        return total
    return _METRICS[style].width(text, size_pt)


SPACE_W_CACHE: dict[tuple[str, float], float] = {}


def space_width(style: str, size_pt: float) -> float:
    key = (style, size_pt)
    if key not in SPACE_W_CACHE:
        SPACE_W_CACHE[key] = measure(" ", style, size_pt)
    return SPACE_W_CACHE[key]


def inline_to_atoms(children: list[dict]) -> list[dict]:
    """문단 안의 인라인 노드(글자·굵게·코드·이미지)를 '붙어야 하는 덩어리' 단위로 펼친다."""
    atoms: list[dict] = []
    pending_space = [True]

    def walk(nodes: list[dict], style: str) -> None:
        for child in nodes:
            t = child["type"]
            if t == "text":
                raw = sanitize(child["raw"])
                leading = raw[:1] == " "
                trailing = raw[-1:] == " "
                words = raw.split()
                for i, w in enumerate(words):
                    sb = True if i > 0 else (leading or pending_space[0])
                    atoms.append({"text": w, "style": style, "space_before": sb})
                pending_space[0] = trailing or (not words and pending_space[0])
            elif t == "strong":
                walk(child["children"], "bold")
            elif t in ("emphasis", "link"):
                walk(child.get("children", []), style)
            elif t == "codespan":
                atoms.append({"text": sanitize(child["raw"]), "style": "code", "space_before": pending_space[0]})
                pending_space[0] = False
            elif t in ("linebreak", "softbreak"):
                atoms.append({"text": "\n", "style": "break", "space_before": False})
                pending_space[0] = False
            elif t == "image":
                atoms.append({"text": None, "style": "image", "attrs": child["attrs"]})
                pending_space[0] = True
            else:
                raw = child.get("raw", "")
                if raw:
                    atoms.append({"text": raw, "style": style, "space_before": pending_space[0]})
                    pending_space[0] = False

    walk(children, "regular")
    return atoms


def wrap_atoms(atoms: list[dict], size_pt: float, max_width_pt: float) -> list[list[tuple[dict, float]]]:
    """atom 목록을 줄로 나눈다. 반환: [[(atom, x시작pt), ...], ...]"""
    lines: list[list[tuple[dict, float]]] = []
    cur: list[tuple[dict, float]] = []
    cur_w = 0.0
    for atom in atoms:
        if atom["style"] == "break":
            lines.append(cur)
            cur, cur_w = [], 0.0
            continue
        style = atom["style"] if atom["style"] != "image" else "regular"
        w = measure(atom["text"], style, size_pt) if atom["text"] else 0.0
        sp = space_width(style, size_pt) if (atom.get("space_before") and cur) else 0.0
        if cur and cur_w + sp + w > max_width_pt:
            lines.append(cur)
            cur, cur_w = [], 0.0
            sp = 0.0
        x0 = cur_w + sp
        cur.append((atom, x0))
        cur_w = x0 + w
    if cur:
        lines.append(cur)
    return lines


class PdfBuilder:
    def __init__(self, out_path: Path) -> None:
        self.pdf = PdfPages(out_path)
        self.fig = None
        self.y = 0.0  # 인치, 페이지 위에서부터
        self._new_page()

    def _new_page(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.y = MARGIN_TOP

    def ensure_space(self, needed_in: float) -> None:
        if self.y + needed_in > PAGE_H - MARGIN_BOTTOM:
            self._new_page()

    def _xfrac(self, x_in: float) -> float:
        return x_in / PAGE_W

    def _yfrac(self, y_in: float) -> float:
        return 1 - y_in / PAGE_H

    def hline(self, color: str = RULE, lw: float = 0.8, pad_above: float = 0.04) -> None:
        self.y += pad_above
        y = self._yfrac(self.y)
        self.fig.add_artist(
            plt.Line2D(
                [self._xfrac(MARGIN_X), self._xfrac(PAGE_W - MARGIN_X)],
                [y, y], color=color, linewidth=lw, transform=self.fig.transFigure,
            )
        )
        self.y += 0.06

    def spacer(self, h_in: float) -> None:
        self.y += h_in

    def draw_atoms_block(
        self, atoms: list[dict], size_pt: float, *, x0_in: float = MARGIN_X, max_width_pt: float | None = None,
        color: str = INK, bold_color: str | None = None,
    ) -> None:
        max_w = max_width_pt if max_width_pt is not None else (PAGE_W - MARGIN_X - x0_in) * 72
        lines = wrap_atoms(atoms, size_pt, max_w)
        line_h_in = size_pt * LEADING / 72
        for line in lines:
            self.ensure_space(line_h_in)
            for atom, x0_pt in line:
                x_in = x0_in + x0_pt / 72
                style = atom["style"]
                if style == "image":
                    continue
                if style == "code":
                    w_pt = measure(atom["text"], "code", size_pt)
                    pad = 1.6
                    rect = FancyBboxPatch(
                        (self._xfrac(x_in - pad / 72), self._yfrac(self.y + size_pt / 72 * 0.98)),
                        (w_pt + 2 * pad) / 72 / PAGE_W, (size_pt * 1.22) / 72 / PAGE_H,
                        boxstyle="round,pad=0,rounding_size=0.004", linewidth=0,
                        facecolor=CODE_BG, transform=self.fig.transFigure, zorder=1,
                    )
                    self.fig.add_artist(rect)
                    seg_x = x_in
                    for seg, is_hangul in code_segments(atom["text"]):
                        if is_hangul:
                            self.fig.text(
                                self._xfrac(seg_x), self._yfrac(self.y), seg,
                                fontsize=size_pt, fontproperties=REGULAR_FP,
                                color=CODE_FG, ha="left", va="top", zorder=2,
                            )
                            seg_x += measure(seg, "regular", size_pt) / 72
                        else:
                            self.fig.text(
                                self._xfrac(seg_x), self._yfrac(self.y), seg,
                                fontsize=size_pt, fontproperties=MONO_FP,
                                color=CODE_FG, ha="left", va="top", zorder=2,
                            )
                            seg_x += measure(seg, "code", size_pt) / 72
                else:
                    c = (bold_color or color) if style == "bold" else color
                    fp = BOLD_FP if style == "bold" else REGULAR_FP
                    self.fig.text(
                        self._xfrac(x_in), self._yfrac(self.y), atom["text"],
                        fontsize=size_pt, fontproperties=fp,
                        color=c, ha="left", va="top",
                    )
            self.y += line_h_in

    def paragraph(self, children: list[dict], *, size_pt: float = BODY_SIZE, color: str = INK) -> None:
        if len(children) == 1 and children[0]["type"] == "image":
            self.image(children[0]["attrs"]["url"], caption=_plain_text(children[0].get("children", [])))
            return
        atoms = inline_to_atoms(children)
        self.draw_atoms_block(atoms, size_pt, color=color)
        self.spacer(size_pt * (LEADING - 1) / 72 + 0.06)

    def heading(self, level: int, children: list[dict]) -> None:
        text = _plain_text(children)
        if level == 1:
            self.ensure_space(0.55)
            self.fig.text(
                self._xfrac(MARGIN_X), self._yfrac(self.y), text,
                fontsize=H1_SIZE, fontproperties=BOLD_FP, color=INK, ha="left", va="top",
            )
            self.y += H1_SIZE * 1.25 / 72
            self.hline(color=INK, lw=1.4, pad_above=0.0)
            self.spacer(0.14)
        elif level == 2:
            self.ensure_space(0.5)
            self.spacer(0.12)
            self.fig.text(
                self._xfrac(MARGIN_X), self._yfrac(self.y), text,
                fontsize=H2_SIZE, fontproperties=BOLD_FP, color=INK, ha="left", va="top",
            )
            self.y += H2_SIZE * 1.3 / 72
            self.hline(color=RULE, lw=0.9, pad_above=0.0)
            self.spacer(0.1)
        else:
            self.ensure_space(0.35)
            self.spacer(0.08)
            self.fig.text(
                self._xfrac(MARGIN_X), self._yfrac(self.y), text,
                fontsize=H3_SIZE, fontproperties=BOLD_FP, color=ACCENT, ha="left", va="top",
            )
            self.y += H3_SIZE * 1.35 / 72
            self.spacer(0.06)

    def block_quote(self, node: dict) -> None:
        for p in node["children"]:
            if p["type"] != "paragraph":
                continue
            atoms = inline_to_atoms(p["children"])
            bar_x = MARGIN_X
            lines = wrap_atoms(atoms, QUOTE_SIZE, (PAGE_W - 2 * MARGIN_X - 0.18) * 72)
            start_y = self.y
            self.draw_atoms_block(atoms, QUOTE_SIZE, x0_in=MARGIN_X + 0.18, color=MUTED)
            end_y = self.y
            if lines:
                self.fig.add_artist(
                    Rectangle(
                        (self._xfrac(bar_x), self._yfrac(end_y)),
                        0.035 / PAGE_W, (end_y - start_y) / PAGE_H,
                        facecolor=RULE, edgecolor="none", transform=self.fig.transFigure,
                    )
                )
        self.spacer(0.08)

    def code_block(self, raw: str) -> None:
        lines = sanitize(raw).rstrip("\n").split("\n")
        line_h_in = CODE_SIZE * 1.5 / 72
        pad_in = 0.12
        self.ensure_space(pad_in * 2 + line_h_in)
        block_start_y = self.y
        self.spacer(pad_in)
        for ln in lines:
            self.ensure_space(line_h_in)
            cmd, sep, comment = ln.partition("#")
            self.fig.text(
                self._xfrac(MARGIN_X + 0.14), self._yfrac(self.y), cmd,
                fontsize=CODE_SIZE, fontproperties=MONO_FP,
                color=INK, ha="left", va="top",
            )
            if sep:
                cmd_w_pt = measure(cmd, "code", CODE_SIZE)
                self.fig.text(
                    self._xfrac(MARGIN_X + 0.14 + cmd_w_pt / 72), self._yfrac(self.y), sep + comment,
                    fontsize=CODE_SIZE, fontproperties=REGULAR_FP,
                    color=MUTED, ha="left", va="top",
                )
            self.y += line_h_in
        self.spacer(pad_in)
        rect = Rectangle(
            (self._xfrac(MARGIN_X), self._yfrac(self.y)),
            (PAGE_W - 2 * MARGIN_X) / PAGE_W, (self.y - block_start_y) / PAGE_H,
            facecolor=CODE_BG, edgecolor=RULE, linewidth=0.8, transform=self.fig.transFigure, zorder=0,
        )
        self.fig.add_artist(rect)
        self.fig.texts[-len(lines):]  # no-op, keeps text artists already added (zorder default above rect's 0)
        self.spacer(0.1)

    def list_block(self, node: dict, depth: int = 0) -> None:
        marker = "–" if depth > 0 else "•"
        indent = 0.22 + depth * 0.22
        for item in node["children"]:
            block_children = []
            nested_lists = []
            for c in item["children"]:
                if c["type"] == "block_text":
                    block_children = c["children"]
                elif c["type"] == "paragraph":
                    block_children = c["children"]
                elif c["type"] == "list":
                    nested_lists.append(c)
            atoms = inline_to_atoms(block_children)
            lines = wrap_atoms(atoms, BODY_SIZE, (PAGE_W - 2 * MARGIN_X - indent) * 72)
            line_h_in = BODY_SIZE * LEADING / 72
            if lines:
                self.ensure_space(line_h_in)
                self.fig.text(
                    self._xfrac(MARGIN_X + indent - 0.16), self._yfrac(self.y), marker,
                    fontsize=BODY_SIZE, fontproperties=BOLD_FP, color=ACCENT, ha="left", va="top",
                )
            self.draw_atoms_block(atoms, BODY_SIZE, x0_in=MARGIN_X + indent, color=INK)
            for nl in nested_lists:
                self.list_block(nl, depth + 1)
            self.spacer(0.035)
        self.spacer(0.06)

    def image(self, url: str, caption: str = "") -> None:
        path = REPORTS_DIR / url
        if not path.exists():
            return
        img = Image.open(path)
        w_px, h_px = img.size
        max_w_in = PAGE_W - 2 * MARGIN_X
        max_h_in = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM - 0.4
        scale = min(max_w_in / (w_px / 150), max_h_in / (h_px / 150), 1.0) if w_px else 1.0
        draw_w_in = (w_px / 150) * scale
        draw_h_in = (h_px / 150) * scale
        needed = draw_h_in + (0.22 if caption else 0.05)
        self.ensure_space(min(needed, PAGE_H - MARGIN_TOP - MARGIN_BOTTOM))
        x_in = MARGIN_X + (max_w_in - draw_w_in) / 2
        ax = self.fig.add_axes([
            self._xfrac(x_in), self._yfrac(self.y + draw_h_in),
            draw_w_in / PAGE_W, draw_h_in / PAGE_H,
        ])
        ax.imshow(img)
        ax.axis("off")
        self.y += draw_h_in + 0.06
        if caption:
            self.draw_atoms_block(
                [{"text": w, "style": "regular", "space_before": i > 0} for i, w in enumerate(caption.split())],
                8.4, color=MUTED,
            )
        self.spacer(0.12)

    def table(self, node: dict) -> None:
        head = next(c for c in node["children"] if c["type"] == "table_head")
        body = next((c for c in node["children"] if c["type"] == "table_body"), {"children": []})
        headers = [_plain_text(c["children"]) for c in head["children"]]
        rows = [[_cell_atoms(c["children"]) for c in r["children"]] for r in body["children"]]
        n_cols = len(headers)

        raw_widths = []
        for i in range(n_cols):
            col_texts = [headers[i]] + [_plain_text_from_atoms(r[i]) for r in rows]
            w = max(measure(t, "bold", TABLE_SIZE) for t in col_texts)
            raw_widths.append(min(max(w, 42), 220))
        total = sum(raw_widths)
        scale = (CONTENT_W_PT - 16) / total if total > 0 else 1.0
        col_w = [w * scale for w in raw_widths]
        col_x = [MARGIN_X]
        for w in col_w[:-1]:
            col_x.append(col_x[-1] + w / 72)

        pad = 5
        header_h_in = TABLE_SIZE * LEADING / 72 + 0.09

        def row_height(cells: list[list[dict]]) -> float:
            max_lines = 1
            for i, atoms in enumerate(cells):
                lines = wrap_atoms(atoms, TABLE_SIZE, col_w[i] - 2 * pad)
                max_lines = max(max_lines, len(lines) or 1)
            return max_lines * TABLE_SIZE * LEADING / 72 + 0.08

        self.spacer(0.06)
        self.ensure_space(header_h_in + 0.3)
        table_top = self.y
        self.fig.add_artist(Rectangle(
            (self._xfrac(MARGIN_X), self._yfrac(self.y + header_h_in)),
            CONTENT_W_IN / PAGE_W, header_h_in / PAGE_H,
            facecolor="#eef1f5", edgecolor="none", transform=self.fig.transFigure, zorder=0,
        ))
        for i, h in enumerate(headers):
            self.fig.text(
                self._xfrac(col_x[i] + pad / 72), self._yfrac(self.y + 0.045), h,
                fontsize=TABLE_SIZE, fontproperties=BOLD_FP, color=INK, ha="left", va="top",
            )
        self.y += header_h_in

        for r_i, cells in enumerate(rows):
            rh = row_height(cells)
            if self.y + rh > PAGE_H - MARGIN_BOTTOM:
                self._new_page()
                table_top = self.y
            if r_i % 2 == 1:
                self.fig.add_artist(Rectangle(
                    (self._xfrac(MARGIN_X), self._yfrac(self.y + rh)),
                    CONTENT_W_IN / PAGE_W, rh / PAGE_H,
                    facecolor="#f7f8fa", edgecolor="none", transform=self.fig.transFigure, zorder=0,
                ))
            for i, atoms in enumerate(cells):
                y_save = self.y
                self.draw_atoms_block(atoms, TABLE_SIZE, x0_in=col_x[i] + pad / 72, max_width_pt=col_w[i] - 2 * pad)
                self.y = y_save
            self.y += rh
        bottom = self.y
        self.fig.add_artist(plt.Line2D(
            [self._xfrac(MARGIN_X), self._xfrac(MARGIN_X)], [self._yfrac(table_top), self._yfrac(bottom)],
            color=RULE, linewidth=0.8, transform=self.fig.transFigure,
        ))
        self.fig.add_artist(plt.Line2D(
            [self._xfrac(MARGIN_X + CONTENT_W_IN), self._xfrac(MARGIN_X + CONTENT_W_IN)],
            [self._yfrac(table_top), self._yfrac(bottom)],
            color=RULE, linewidth=0.8, transform=self.fig.transFigure,
        ))
        self.hline(color=RULE, lw=0.8, pad_above=0.0)
        self.spacer(0.16)

    def finish(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.pdf.close()


def _plain_text(children: list[dict]) -> str:
    out = []
    for c in children:
        if c["type"] == "text":
            out.append(sanitize(c["raw"]))
        elif c["type"] == "codespan":
            out.append(sanitize(c["raw"]))
        elif "children" in c:
            out.append(_plain_text(c["children"]))
    return "".join(out)


def _cell_atoms(children: list[dict]) -> list[dict]:
    return inline_to_atoms(children)


def _plain_text_from_atoms(atoms: list[dict]) -> str:
    return " ".join(a["text"] for a in atoms if a.get("text"))


def build(md_path: Path, out_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    parser = mistune.create_markdown(renderer=None, plugins=["table", "strikethrough"])
    ast = parser(text)

    b = PdfBuilder(out_path)
    for node in ast:
        t = node["type"]
        if t == "heading":
            b.heading(node["attrs"]["level"], node["children"])
        elif t == "paragraph":
            b.paragraph(node["children"])
        elif t == "block_quote":
            b.block_quote(node)
        elif t == "block_code":
            b.code_block(node["raw"])
        elif t == "table":
            b.table(node)
        elif t == "list":
            b.list_block(node)
        elif t == "blank_line":
            continue
        else:
            continue
    b.finish()


def main() -> None:
    md_path = REPORTS_DIR / "report.md"
    out_path = REPORTS_DIR / "report.pdf"
    build(md_path, out_path)
    print(f"저장: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
