"""Layout gate: catch overfull boxes and colliding text in a compiled paper.

Usage: python check_layout.py <paper.pdf> [<texlog>]

Checks:
1. If a TeX log is given, report Overfull \\hbox/\\vbox warnings above 2pt.
2. Geometry scan of the PDF: flag pairs of words whose bounding boxes overlap
   substantially (text printed on top of other text, as happens when a table
   overflows its column into a neighbor), and words extending past the page's
   right text edge.

Exit code 0 = clean, 1 = findings.
"""

from __future__ import annotations

import re
import sys

import pymupdf


def overlap_area(a, b) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def check_pdf(path: str) -> list[str]:
    findings: list[str] = []
    doc = pymupdf.open(path)
    # Pass 1: the document-level justified right margin. Per page, frequent
    # 1pt bins of word right-edges mark justified line ends; the document
    # margin is the rightmost frequent edge seen anywhere. Indented blocks
    # (e.g., Springer abstracts) and short title pages then cannot drag the
    # estimate inward.
    # The margin is the rightmost edge that is common across the document
    # (at least a quarter as frequent as the single most common edge), so a
    # handful of aligned rows in one overflowing table cannot redefine it.
    edge_counts: dict[int, int] = {}
    for page in doc:
        for w in page.get_text("words"):
            edge_counts[int(w[2])] = edge_counts.get(int(w[2]), 0) + 1
    if not edge_counts:
        return findings
    top = max(edge_counts.values())
    text_right = float(max(edge for edge, count in edge_counts.items() if count >= max(5, top // 4)))

    for page_index, page in enumerate(doc, start=1):
        words = page.get_text("words")  # x0, y0, x1, y1, text, block, line, word
        if not words:
            continue
        for w in words:
            if w[2] > text_right + 4.0:
                findings.append(
                    f"page {page_index}: word '{w[4][:30]}' extends {w[2]-text_right:.1f}pt past the text edge"
                )

        # collision scan between words of different blocks
        by_row: dict[int, list] = {}
        for w in words:
            by_row.setdefault(int(w[1] // 8), []).append(w)
        reported = 0
        for row_words in by_row.values():
            for i in range(len(row_words)):
                for j in range(i + 1, len(row_words)):
                    a, b = row_words[i], row_words[j]
                    if a[5] == b[5]:  # same block: normal adjacency
                        continue
                    ra = pymupdf.Rect(a[:4])
                    rb = pymupdf.Rect(b[:4])
                    inter = overlap_area(ra, rb)
                    smaller = min(ra.width * ra.height, rb.width * rb.height)
                    if smaller > 0 and inter / smaller > 0.35:
                        findings.append(
                            f"page {page_index}: text collision '{a[4][:20]}' overlaps '{b[4][:20]}'"
                        )
                        reported += 1
                        if reported > 5:
                            break
                if reported > 5:
                    break

        # Pass 3: two-column pages. Column starts are the two dominant word
        # x0 positions at least 120pt apart (templates differ in where the
        # gutter sits, so the page midpoint is not used). A word that starts
        # in the left column and reaches the right column's start is an
        # overflow (typically a table wider than \columnwidth), unless its
        # block spans both columns (titles, author blocks, wide figures).
        starts: dict[int, int] = {}
        for w in words:
            starts[int(w[0])] = starts.get(int(w[0]), 0) + 1
        dominant = sorted(((c, x) for x, c in starts.items() if c >= 8), reverse=True)
        cols = []
        for _, x in dominant:
            if all(abs(x - c) >= 120 for c in cols):
                cols.append(x)
            if len(cols) == 2:
                break
        if len(cols) == 2:
            # Hanging indents (reference lists) make an indented x0 the most
            # frequent one; the column starts at the leftmost frequent x0
            # within 30pt of each dominant bin.
            # (a table column aligned a few points left of the gutter must not
            # be mistaken for the column start, so the candidate needs at least
            # half the dominant bin's count)
            dom_count = {x: c for c, x in dominant}
            cols = [min(x for x, c in starts.items() if c >= max(8, dom_count[col] // 2) and col - 30 <= x <= col) for col in cols]
            right_left = float(max(cols))
            blocks = {b[5]: (b[0], b[2]) for b in page.get_text("blocks")}
            # Rows of the right column by block, so a crossing only counts
            # where text from ANOTHER block sits beside it in the right
            # column; a centered or running-header line whose own tail
            # passes the gutter is not beside itself.
            right_rows: dict[int, set] = {}
            for v in words:
                if v[0] >= right_left - 1:
                    right_rows.setdefault(int(v[1] // 6), set()).add(v[5])
            reported_cross = 0
            for w in words:
                bx0, bx1 = blocks.get(w[5], (w[0], w[2]))
                # a block spanning both columns (title, author line, wide caption)
                # runs well into the right column; an overflowing table stops
                # just past the gutter
                spans_both = bx0 < right_left - 30 and bx1 > right_left + 0.5 * (text_right - right_left)
                beside = any(right_rows.get(int(w[1] // 6) + k, set()) - {w[5]} for k in (-1, 0, 1))
                # the word's block starts in the left column (table cells near
                # the gutter start close to the right column, so the word's own
                # x0 is not a usable test) and the word reaches the right column
                if bx0 < right_left - 30 and w[0] < right_left - 1 and w[2] > right_left - 0.5 and beside and not spans_both:
                    findings.append(
                        f"page {page_index}: '{w[4][:30]}' crosses into the right column (x1={w[2]:.1f} >= {right_left:.1f})"
                    )
                    reported_cross += 1
                    if reported_cross > 5:
                        break
    return findings


def check_log(path: str) -> list[str]:
    findings = []
    try:
        log = open(path, errors="ignore").read()
    except OSError:
        return [f"could not read log {path}"]
    for match in re.finditer(r"Overfull \\[hv]box \(([\d.]+)pt too wide.*", log):
        if float(match.group(1)) > 2.0:
            findings.append(match.group(0)[:120])
    return findings


if __name__ == "__main__":
    pdf = sys.argv[1]
    # Refuse a stale PDF: if a .tex with the same stem is newer than the PDF,
    # the compile did not run (or failed silently) and gating it is meaningless.
    import os
    stem = os.path.splitext(pdf)[0]
    for cand in (stem + ".tex",):
        if os.path.exists(cand) and os.path.getmtime(cand) > os.path.getmtime(pdf):
            print(f"LAYOUT GATE: REFUSED - {cand} is newer than {pdf}; recompile first")
            sys.exit(2)
    problems = check_pdf(pdf)
    if len(sys.argv) > 2:
        problems += [f"texlog: {p}" for p in check_log(sys.argv[2])]
    if problems:
        print(f"LAYOUT GATE: {len(problems)} finding(s)")
        for p in problems[:40]:
            print(" -", p)
        sys.exit(1)
    print("LAYOUT GATE: clean")
