"""Summarize the 2026-11-21 scale/learning-rate control (batch 1) and batch 2 (best-phase delay, estimated statistics)
for TCOM v29 blind review (JUDGED M2a, M1b, M3d, M5a). Seeds 51024109-116 for batch 1, 101-116 for batch 2.
Usage: python3 scale_control_summary.py <results dir with results/e1, results/e2> <original formal dir>"""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import sys, json, glob, os, numpy as np
from scipy.stats import wilcoxon
D, F = sys.argv[1], sys.argv[2]
def fin(path): return 100 * json.load(open(path))['final_acc']
def align(path):
    a = [json.loads(l) for l in open(path)]
    cos = np.array([x['cos'] for x in a]); nh = np.array([x['nh'] for x in a]); nt = np.array([x['nt'] for x in a])
    return dict(cos=float(cos.mean()), neg=float((cos < 0).mean()), ratio=float(np.mean(nh / np.maximum(nt, 1e-12))))
S1 = range(51024109, 51024117); S2 = range(51024101, 51024117)
out = {}
def table(stage, seeds, arm, lr, norm):
    tag = lambda s: f'{D}/{stage}/MOB_{s}_{arm}_lr{lr}_{norm}'
    acc = [fin(tag(s) + '.json') for s in seeds]; al = [align(tag(s) + '.align.jsonl') for s in seeds]
    return dict(acc=acc, mean=float(np.mean(acc)), cos=float(np.mean([x['cos'] for x in al])), neg=float(np.mean([x['neg'] for x in al])), ratio=float(np.mean([x['ratio'] for x in al])))
for arm in ['wiener', 'unitary_stat', 'pred_mf']:
    for lr in ['0.025', '0.05', '0.1']: out[f'{arm}|lr{lr}|spec'] = table('e1', S1, arm, lr, 'spec')
for arm in ['wiener', 'pred_mf']: out[f'{arm}|lr0.05|frob'] = table('e1', S1, arm, '0.05', 'frob')
for arm in ['wait_best', 'wiener_est64', 'unitary_stat_est64', 'pred_mf_est64']: out[f'{arm}|lr0.05|spec|e2'] = table('e2', S2, arm, '0.05', 'spec')
orig = {a: [fin(f'{F}/MOB_{s}_{a}.json') for s in S2] for a in ['wiener', 'unitary_stat', 'pred_mf', 'wait', 'phase_stat']}
for k, v in out.items(): print(f"{k:34s} mean {v['mean']:5.1f}  cos {v['cos']:.3f}  neg {v['neg']:.2f}  |gh|/|g| {v['ratio']:.2f}  per-seed {[round(x,1) for x in v['acc']]}")
print('original 16-seed means', {a: round(float(np.mean(v)), 1) for a, v in orig.items()})
print('original 109-116 means', {a: round(float(np.mean(v[8:])), 1) for a, v in orig.items()})
def pair(x, y, name):
    x, y = np.array(x), np.array(y); d = x - y
    print(f"{name:46s} diff {d.mean():+5.1f}  wins {(d>0).sum()}/{len(d)}  two-sided p {wilcoxon(x,y).pvalue:.3f}")
U = out['unitary_stat|lr0.05|spec']['acc']
pair(out['wiener|lr0.05|frob']['acc'], U, 'Wiener energy-matched vs Unitary (109-116)')
pair(out['pred_mf|lr0.05|frob']['acc'], U, 'Matched energy-matched vs Unitary')
pair(out['wiener|lr0.05|frob']['acc'], out['pred_mf|lr0.05|frob']['acc'], 'Wiener vs Matched, both energy-matched')
best = lambda arm: [max(out[f'{arm}|lr{lr}|spec']['acc'][i] for lr in ['0.025', '0.05', '0.1']) for i in range(8)]
pair(best('wiener'), best('unitary_stat'), 'Wiener vs Unitary, per-seed best of 3 lr')
for lr in ['0.025', '0.05', '0.1']: pair(out[f'wiener|lr{lr}|spec']['acc'], out[f'unitary_stat|lr{lr}|spec']['acc'], f'Wiener vs Unitary at lr {lr}')
pair(out['wiener|lr0.05|spec']['acc'], orig['wiener'][8:], 'Wiener repeat vs original run (same seeds)')
pair(out['unitary_stat|lr0.05|spec']['acc'], orig['unitary_stat'][8:], 'Unitary repeat vs original run')
pair(out['wiener_est64|lr0.05|spec|e2']['acc'], out['unitary_stat_est64|lr0.05|spec|e2']['acc'], 'est64: Wiener vs Unitary (16)')
pair(out['wiener_est64|lr0.05|spec|e2']['acc'], out['pred_mf_est64|lr0.05|spec|e2']['acc'], 'est64: Wiener vs Matched (16)')
pair(out['wiener_est64|lr0.05|spec|e2']['acc'], orig['wiener'], 'est64 Wiener vs exact-statistics Wiener (16)')
pair(out['wait_best|lr0.05|spec|e2']['acc'], orig['wait'], 'best-phase delay vs original delay (16)')
pair(out['wait_best|lr0.05|spec|e2']['acc'], orig['phase_stat'], 'best-phase delay vs phase-only (16)')
pair(orig['wiener'], out['wait_best|lr0.05|spec|e2']['acc'], 'Wiener vs best-phase delay (16)')
st = [json.load(open(p))['blocks'] for p in sorted(glob.glob(f'{D}/banks/MOB2_*_stats.json'))]
lat = np.mean([np.average([b['extra_wait_s'] for b in s], weights=[b['updates'] for b in s]) for s in st]) * 1e3
print(f'best-phase delay: mean added latency {lat:.1f} ms, waits in {np.mean([np.mean([b["extra_wait_s"]>0 for b in s]) for s in st]):.2f} of segments')
json.dump(dict(runs=out, original=orig, delay_latency_ms=float(lat)), open(os.path.join(os.path.dirname(__file__), '..', 'out', 'scale_control.json'), 'w'), indent=1)
