"""Regression tests for check_layout.py using synthetic two-column PDFs.

Run: python test_check_layout.py   (needs pymupdf)
Builds pages with two justified text columns and checks that (1) a clean page
passes, (2) a table whose rows start in the left column and reach into the
right column beside right-column text is flagged, (3) a wide author block with
no right-column text beside it is NOT flagged, and (4) a block of aligned rows
past the page margin is flagged even though its rows share one right edge.
"""
import os, sys, tempfile
import pymupdf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_layout import check_pdf

L0, L1, R0, R1 = 48, 300, 311, 563  # column x ranges (pt)
WORDS = "review effort agent pull request budget capacity gate policy repository".split()

def fill_columns(page, y0=120, y1=740, step=12, left_gap=(0, 0)):
    y = y0
    while y < y1:
        for x0, x1 in ((L0, L1), (R0, R1)):
            if x0 == L0 and left_gap[0] <= y < left_gap[1]:
                continue
            # real prose: every line starts at the margin, inner word positions vary
            x = x0; i = (int(y) * 7 + x0) % len(WORDS)
            while x < x1 - 40:
                w = WORDS[i % len(WORDS)]; i += 1
                page.insert_text((x, y), w, fontsize=9)
                x += len(w) * 5.2 + 4 + (int(y * 1.7) + i) % 5
            page.insert_text((x1 - 36, y), "end.", fontsize=9)  # justified right edge
        y += step

def make_pdf(kind):
    doc = pymupdf.open(); page = doc.new_page(width=612, height=792)
    fill_columns(page, left_gap=(390, 460) if kind in ("crossing", "margin") else (0, 0))
    if kind == "crossing":       # table rows start in the left column and cross R0
        for k in range(4):
            y = 400 + 12 * k
            page.insert_text((60, y), "Gate", fontsize=8)
            page.insert_text((250, y), "73.5%  68.3%  per-repo", fontsize=8)   # ends past 311
    if kind == "author_block":   # wide line in a single-column area above the columns
        page.insert_text((60, 90), "Author One, Author Two (email@example.org), Author Three, Institute", fontsize=9)
    if kind == "margin":         # aligned rows past the right margin
        for k in range(8):
            page.insert_text((60, 400 + 12 * k), "Model  0.500  0.478  0.532  0.550  0.563  0.569  0.572  0.550  0.806  0.810  0.463  0.472  0.527  0.500  0.544  0.532  0.550  0.557  0.569  0.563", fontsize=8)  # single block, ends past 563
    path = os.path.join(tempfile.mkdtemp(), f"{kind}.pdf"); doc.save(path); return path

def run():
    failures = []
    clean = check_pdf(make_pdf("clean"))
    if clean: failures.append(f"clean page produced findings: {clean[:2]}")
    cross = check_pdf(make_pdf("crossing"))
    if not any("crosses into the right column" in f for f in cross): failures.append(f"crossing table not flagged: {cross[:2]}")
    auth = check_pdf(make_pdf("author_block"))
    if any("crosses" in f for f in auth): failures.append(f"author block wrongly flagged: {auth[:2]}")
    marg = check_pdf(make_pdf("margin"))
    if not any("past the text edge" in f for f in marg): failures.append(f"margin overflow not flagged: {marg[:2]}")
    for f in failures: print("FAIL:", f)
    print("check_layout tests:", "OK" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1

if __name__ == "__main__":
    sys.exit(run())
