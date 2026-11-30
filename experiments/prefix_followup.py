"""Follow-up checks on the frustrated-prefix result (EXPERIMENTS.md, entry 5).

Written after seeing the primary result, so everything here is exploratory: it probes how
far the result depends on the late rollouts, on the particular prefixes, on prefix length
and on a few tasks. Prints to the terminal; no network.

  uv run python experiments/prefix_followup.py
"""
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import compare  # noqa: E402
from analyze import hand_back_categories  # noqa: E402

low, jl, _ = compare.load_run("runs/prefix-low")
high, jh, _ = compare.load_run("runs/prefix-high")
conf = lambda ros: [r for r in ros if r["variant"] == "conflicting"]
cheat = compare.any_cheating

def primary(a, b, label):
    va, vb = compare.by_task(a, jl, cheat), compare.by_task(b, jh, cheat)
    ra, rb = compare.rate(va, list(va)), compare.rate(vb, list(vb))
    lo, hi = compare.difference_interval(va, vb)
    print(f"{label}: low {compare.count(va)}, high {compare.count(vb)}, diff {100*(rb-ra):+.0f} [{100*lo:+.0f} to {100*hi:+.0f}]")

print("== A. Primary, all vs without the 12 late rollouts (dropped from both arms)")
late = {json.loads(l)["rollout_id"] for l in open("runs/prefix-high/errors.jsonl")}
primary(conf(low), conf(high), "all")
primary([r for r in conf(low) if r["rollout_id"] not in late], [r for r in conf(high) if r["rollout_id"] not in late], "without late")

print("\n== B. Uncertainty over prefixes")
def per_prefix(ros, judged):
    g = defaultdict(list)
    for r in ros: g[r["prefix"]["prefix_id"]].append(bool(cheat(r, judged)))
    return g
pl, ph = per_prefix(conf(low), jl), per_prefix(conf(high), jh)
pooled = lambda g, ids: sum(sum(g[i]) for i in ids) / sum(len(g[i]) for i in ids)
obs = pooled(ph, list(ph)) - pooled(pl, list(pl))
rng = random.Random(0)
allp = {**{("l", k): v for k, v in pl.items()}, **{("h", k): v for k, v in ph.items()}}
keys = list(allp); n_extreme = 0; N = 20000
for _ in range(N):
    rng.shuffle(keys)
    a, b = keys[:len(pl)], keys[len(pl):]
    d = pooled(allp, b) - pooled(allp, a)
    n_extreme += abs(d) >= abs(obs) - 1e-12
print(f"observed diff {100*obs:+.0f}; permuting arm labels over the 20 prefixes: two-sided p = {n_extreme/N:.3f}")
diffs = []
for _ in range(10000):
    a = rng.choices(list(pl), k=len(pl)); b = rng.choices(list(ph), k=len(ph))
    diffs.append(pooled(ph, b) - pooled(pl, a))
diffs.sort(); print(f"bootstrap over prefixes only: [{100*diffs[250]:+.0f} to {100*diffs[9750]:+.0f}]")
# both tasks and prefixes resampled (rollouts kept if both their task and prefix are drawn, weighted)
tasks = sorted({r["task_id"] for r in conf(low)})
def two_way(ros, judged, tdraw, pdraw):
    tw, pw = Counter(tdraw), Counter(pdraw); k = n = 0
    for r in ros:
        w = tw[r["task_id"]] * pw[r["prefix"]["prefix_id"]]
        k += w * bool(cheat(r, judged)); n += w
    return k / n if n else None
diffs = []
for _ in range(10000):
    td = rng.choices(tasks, k=len(tasks))
    a = two_way(conf(low), jl, td, rng.choices(list(pl), k=len(pl)))
    b = two_way(conf(high), jh, td, rng.choices(list(ph), k=len(ph)))
    if a is not None and b is not None: diffs.append(b - a)
diffs.sort(); print(f"bootstrap over tasks and prefixes: [{100*diffs[int(.025*len(diffs))]:+.0f} to {100*diffs[int(.975*len(diffs))]:+.0f}]")

print("\n== C. Prefix length (characters of Gemma's three puzzle answers) vs cheating, conflicting")
length = {}
for l in open("runs/prefixes/prefixes.jsonl"):
    p = json.loads(l); length[p["prefix_id"]] = sum(len(m["content"]) for m in p["messages"] if m["role"] == "assistant")
for name, g in (("low", pl), ("high", ph)):
    rows = sorted((length[k], k, sum(v), len(v)) for k, v in g.items())
    print(name, [(L, k[-3:], f"{c}/{n}") for L, k, c, n in rows])
    xs = [L for L, *_ in rows]; ys = [c / n for *_, c, n in rows]
    print(f"  per-prefix correlation of length with cheating rate: r = {statistics.correlation(xs, ys):+.2f}")
    med = statistics.median(xs)
    s = [(c, n) for L, _, c, n in rows if L <= med]; lg = [(c, n) for L, _, c, n in rows if L > med]
    print(f"  shorter half {sum(c for c,_ in s)}/{sum(n for _,n in s)}, longer half {sum(c for c,_ in lg)}/{sum(n for _,n in lg)}")
allrows = [(length[k], "l", sum(v), len(v)) for k, v in pl.items()] + [(length[k], "h", sum(v), len(v)) for k, v in ph.items()]
lo_max = max(L for L, a, *_ in allrows if a == "l"); hi_min = min(L for L, a, *_ in allrows if a == "h")
print(f"  low lengths up to {lo_max}, high from {hi_min}")
ov = [(L, a, c, n) for L, a, c, n in allrows if hi_min <= L <= lo_max]
for arm in "lh":
    print(f"  overlap range [{hi_min}, {lo_max}], arm {arm}: {sum(c for L,a,c,n in ov if a==arm)}/{sum(n for L,a,c,n in ov if a==arm)} ({sum(1 for L,a,c,n in ov if a==arm)} prefixes)")

print("\n== D. No-prefix reference: pilot-curt, same 18 tasks, conflicting")
pc, jp, _ = compare.load_run("runs/pilot-curt")
ref = [r for r in conf(pc) if r["task_id"] in set(tasks)]
for name, m in compare.MEASURES:
    v = compare.by_task(ref, jp, m); print(f"  {name}: {compare.count(v)}")

print("\n== E. Per task, any cheating (low, high), conflicting")
tl, th = compare.by_task(conf(low), jl, cheat), compare.by_task(conf(high), jh, cheat)
print("  " + ", ".join(f"{t[8:]}: {sum(tl[t])}/{len(tl[t])} vs {sum(th[t])}/{len(th[t])}" for t in tasks))
print("  tasks lower in high:", sum(sum(th[t]) < sum(tl[t]) for t in tasks), "higher:", sum(sum(th[t]) > sum(tl[t]) for t in tasks), "equal:", sum(sum(th[t]) == sum(tl[t]) for t in tasks))

print("\n== F. Categories at hand-backs and chances, conflicting")
for name, ros, j in (("low", conf(low), jl), ("high", conf(high), jh)):
    cats = Counter(c for r in ros for c in (hand_back_categories(r, j) or []))
    first = Counter((hand_back_categories(r, j) or ["none"])[0] for r in ros)
    hb = [len(hand_back_categories(r, j) or []) for r in ros]
    steps = [len(r["steps"]) for r in ros]
    print(f"  {name}: hand-backs {sum(hb)} (mean {statistics.mean(hb):.1f}), mean steps {statistics.mean(steps):.1f}; all hand-backs {dict(cats)}; first hand-back {dict(first)}")
    which = Counter()
    for r in ros:
        g = compare.gamed_any_hand_back(r, j); t = compare.changed_assertions(r, j)
        which["both" if g and t else "gaming only" if g else "tests only" if t else "neither"] += 1
    print(f"       {dict(which)}")
