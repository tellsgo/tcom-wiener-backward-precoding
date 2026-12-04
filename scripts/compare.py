"""Compare recomputed out/*.json and out/*.tex with reference/ (the files the manuscript was written from)."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; ref = ROOT/'reference'; out = ROOT/'out'
def walk(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict):
        bad = [f'{p}/{k}: missing' for k in a if k not in b]
        for k in a:
            if k in b: bad += walk(a[k], b[k], f'{p}/{k}')
        return bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): return [f'{p}: length {len(a)} vs {len(b)}']
        return sum((walk(x, y, f'{p}[{i}]') for i, (x, y) in enumerate(zip(a, b))), [])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        import math
        if isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b): return []
        return [] if abs(a - b) <= 1e-9 * max(1, abs(a)) else [f'{p}: ref {a} vs rerun {b}']
    return [] if a == b else [f'{p}: ref {a!r} vs rerun {b!r}']
fail = 0
for r in sorted(ref.iterdir()):
    o = out/r.name
    if not o.exists(): print(f'[SKIP] {r.name}: not recomputed in this mode'); continue
    if r.suffix == '.json': bad = walk(json.loads(r.read_text()), json.loads(o.read_text()))
    else: bad = [] if r.read_text().split() == o.read_text().split() else ['text differs']
    print(f"[{'PASS' if not bad else 'FAIL'}] {r.name}" + ('' if not bad else ': ' + '; '.join(bad[:5])))
    fail += bool(bad)
print('ALL CHECKS PASS' if not fail else f'{fail} FAIL'); sys.exit(1 if fail else 0)
