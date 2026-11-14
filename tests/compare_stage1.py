"""Check that the digm package reproduces the paper script exactly on stage 1.

  python3 tests/compare_stage1.py logs/vllm_stage1_<...>.json logs/pkg_stage1_<...>.json
Passes when identity/permutation counts and every per-question score are identical.
"""
import json, sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
ok = True
for key in ("same_identity", "same_perm", "tasks"):
    if a.get(key) != b.get(key):
        print(f"  MISMATCH {key}: paper {a.get(key)} vs package {b.get(key)}"); ok = False
for mode in ("full", "identity", "digm", "digm_nofix"):
    if a["res"][mode] != b["res"][mode]:
        diff = [i for i, (x, y) in enumerate(zip(a["res"][mode], b["res"][mode])) if x != y]
        print(f"  MISMATCH res[{mode}] at questions {diff}"); ok = False
ka = [f["k"] for f in a["freed"]]; kb = [f["k"] for f in b["freed"]]
if ka != kb:
    print("  MISMATCH kept-token counts"); ok = False
n = len(a["tasks"])
print(f"  {'PASS' if ok else 'FAIL'}: {n} questions, identity {b['same_identity']}/{n}" +
      (f", perm {b['same_perm']}/{n}" if b.get("same_perm") is not None else ""))
sys.exit(0 if ok else 1)
