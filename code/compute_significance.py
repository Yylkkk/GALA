# =============================================================================
# Reviewer-oriented annotation
# This copy preserves the reported numerical method and experiment protocol.
# Added comments improve readability and map the script to the paper.
# =============================================================================
"""Welch's t-tests (n=5 per cell) comparing GALA with the strongest competing
method in every dataset/noise setting of the main-results table.

Reads mean +/- std directly from aaai_manuscript/main.tex. The stds reported
there are population stds (np.std, ddof=0), so they are converted to sample
variances via var * n/(n-1) before testing.
"""
import os
import re
import numpy as np
from scipy import stats

MAIN_TEX = os.environ.get(
    "GALA_MAIN_TEX",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "analysis_input", "main_results_table.tex"),
)
METHODS = ["DCCAE", "TMC", "ETMC", "DCP", "UIMC", "ECML", "TMNR", "NLC", "GALA"]
N = 5

with open(MAIN_TEX) as f:
    tex = f.read()

start = tex.index(r"\multirow{6}{*}{LandUse21}")
end = tex.index(r"\end{tabular*}", start)
block = tex[start:end]

cell_re = re.compile(r"([\d.]+)\$\\pm\$([\d.]+)")
dataset = None
rows = []
for line in block.splitlines():
    m = re.search(r"\\multirow\{6\}\{\*\}\{([^}]+)\}", line)
    if m:
        dataset = m.group(1)
    if "$\\pm$" not in line:
        continue
    noise = re.search(r"&\s*(\d+)\\%", line).group(1)
    cells = cell_re.findall(line)
    assert len(cells) == 9, (dataset, noise, len(cells))
    rows.append((dataset, int(noise),
                 [(float(a), float(b)) for a, b in cells]))

print(f"{'dataset':<10} {'noise':>5}  {'GALA':>14}  {'best baseline':>22} "
      f"{'diff':>7} {'t':>7} {'df':>5} {'p':>8}  sig")
results = {}
# Compare GALA with the highest-mean baseline in each result row.
for dataset, noise, cells in rows:
    gala_m, gala_s = cells[8]
    base = [(METHODS[i], cells[i][0], cells[i][1]) for i in range(8)]
    bname, bm, bs = max(base, key=lambda x: x[1])
    # ddof=0 std -> sample variance
    v1 = gala_s**2 * N / (N - 1)
    v2 = bs**2 * N / (N - 1)
    se = np.sqrt(v1 / N + v2 / N)
    t = (gala_m - bm) / se
    df = (v1 / N + v2 / N)**2 / ((v1 / N)**2 / (N - 1) + (v2 / N)**2 / (N - 1))
    p = 2 * stats.t.sf(abs(t), df)
    sig = "*" if p < 0.05 else ""
    results[(dataset, noise)] = (bname, gala_m - bm, p)
    print(f"{dataset:<10} {noise:>4}%  {gala_m:6.2f}+-{gala_s:<5.2f}  "
          f"{bname:>6} {bm:6.2f}+-{bs:<5.2f} {gala_m-bm:+7.2f} {t:7.2f} "
          f"{df:5.1f} {p:8.4f}  {sig}")

print("\nLaTeX p-value matrix (rows=datasets, cols=noise levels):")
ds_order = ["LandUse21", "Leaves100", "Scene15", "BBC", "Mfeat", "Digit4k"]
for ds in ds_order:
    vals = []
    for nz in [0, 10, 20, 30, 40, 50]:
        bname, diff, p = results[(ds, nz)]
        cell = f"{p:.3f}" if p >= 0.001 else "$<$0.001"
        if diff > 0 and p < 0.05:
            cell = f"\\textbf{{{cell}}}"
        vals.append(cell)
    print(f"{ds:<10} & " + " & ".join(vals) + r" \\")

n_sig_win = sum(1 for (b, d, p) in results.values() if d > 0 and p < 0.05)
n_win = sum(1 for (b, d, p) in results.values() if d > 0)
n_lose_sig = sum(1 for (b, d, p) in results.values() if d < 0 and p < 0.05)
print(f"\nGALA ahead in {n_win}/36 settings; significantly (p<0.05) in "
      f"{n_sig_win}. Significantly behind in {n_lose_sig}.")
for (ds, nz), (b, d, p) in sorted(results.items()):
    if d < 0:
        print(f"  behind at {ds} {nz}%: diff={d:+.2f} vs {b}, p={p:.3f}")
