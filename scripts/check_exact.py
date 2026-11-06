"""After the exact rerun: compare key results with the values computed independently, and list the values that
had never been computed exactly. Run from the repository root: python scripts/check_exact.py [results]"""

import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
ok = True


def check(label, got, want, tol=0.0006):
    global ok
    good = abs(float(got) - want) <= tol
    ok &= good
    print(f"{'OK ' if good else 'DIFF'}  {label:60s} got {float(got):.4f}  expected {want:.4f}")


prim = pd.read_csv(R / "primary/tests.csv", dtype={"hypothesis": str})
row = lambda fam, h: prim[(prim["family"] == fam) & (prim["hypothesis"] == h)].iloc[0]  # noqa: E731
r = row("topics/main_tests", "ECONOMY"); check("economy share p", r["p"], 0.005194, 0.00005); check("economy share p_Holm (8)", r["p_holm_family"], 0.0416)
r = row("style/outlet_tests", "exclam_per_1k"); check("exclamation marks p", r["p"], 0.000274, 0.00002); check("exclamation marks p_Holm (70)", r["p_holm_all"], 0.0189)
r = row("themes/bertopic_tests", "25"); check("heat waves p", r["p"], 0.000183, 0.00002); check("heat waves p_Holm (70)", r["p_holm_all"], 0.0128)
check("air travel p_Holm (30)", row("themes/bertopic_tests", "17")["p_holm_family"], 0.0310)
check("weather alerts p_Holm (30)", row("themes/bertopic_tests", "19")["p_holm_family"], 0.0387)
r = row("tone/strict_tests", "INFORMATION_SCIENCE"); check("information tone p", r["p"], 0.01557, 0.0002); check("information tone p_Holm (7)", r["p_holm_family"], 0.109, 0.002)
check("politics tone p", row("tone/strict_tests", "POLITICS")["p"], 0.1609, 0.0005)

j = pd.read_csv(R / "robustness/jackknife.csv")
e = j[(j["unit"] == "ECONOMY") & (j["measure"] == "article share")].iloc[0]
check("economy leave-one-out: runs significant", e["runs_holm_significant"], 17, 0)
check(f"economy leave-one-out: max p_Holm (without {e['max_p_holm_without']})", e["max_p_holm"], 0.1657, 0.002)

t = pd.read_csv(R / "robustness/thresholds.csv")
t = t[t["min_units"] == 100]
g = lambda u, m: t[(t["unit"] == u) & (t["measure"] == m)].iloc[0]["p_holm"]  # noqa: E731
check(">=100: economy share p_Holm", g("ECONOMY", "article share"), 0.0275, 0.001)
check(">=100: identity share p_Holm", g("IDENTITY_VALUES", "article share"), 0.0477, 0.001)
check(">=100: politics tone p_Holm", g("POLITICS", "negative share"), 0.0517, 0.001)

for spec, want in [("identity_split", 0.0468), ("strict", 0.0195), ("main_fractional", 0.0418)]:
    s = pd.read_csv(R / f"topics/{spec}_tests.csv")
    col = "p_mean_student_holm" if "p_mean_student_holm" in s else "p_holm"
    check(f"specification {spec}: economy p_Holm", s[s["unit"] == "ECONOMY"].iloc[0][col], want, 0.001)

print("\nNever computed exactly before (old Monte Carlo value in brackets):")
m = pd.read_csv(R / "robustness/month_adjusted.csv")
print(f"  month-adjusted economy p_Holm [.052]: {m[(m['unit']=='ECONOMY')&(m['measure']=='article share')].iloc[0]['p_holm']:.4f}")
s = pd.read_csv(R / "strata/comparisons.csv")
s = s[s["comparison"].str.contains("five collected later")]
print(f"  five later listed sites, economy p_Holm [.051]: {s[(s['unit']=='ECONOMY')&(s['measure']=='article share')].iloc[0]['p_holm']:.4f}")
lo = pd.read_csv(R / "style/leave_one_out.csv")
lo = lo[lo["feature"] == "exclam_per_1k"]
hc = "p_student_holm" if "p_student_holm" in lo else "p_holm"
print(f"  exclamation marks, leave-one-out max p_Holm [.037]: {lo[hc].max():.4f}")
st = pd.read_csv(R / "style/outlet_tests.csv")
for spec, old in [("all listed outlets (non-news domains included)", ".048"), ("main sample without secretele.com", ".019")]:
    x = st[(st["feature"] == "exclam_per_1k") & (st["specification"] == spec)]
    hc = "p_student_holm" if "p_student_holm" in x else "p_holm"
    print(f"  exclamation marks, {spec} [{old}]: {x.iloc[0][hc]:.4f}")
print("\nALL MATCH" if ok else "\nSOME VALUES DIFFER: stop and check before using the new results")
