"""Round-based training on the full corpus, one protocol for every method (11/16 night, aligned with Hao).

Methods differ only in the sampling weights each round trains with; everything else is fixed:

  round 0     uniform weights over the agent_split training pool, --round0-steps from scratch (shared:
              the same seed gives the same round-0 checkpoint, so make it once and copy it)
  round r>=1  --steps steps from the previous round's checkpoint, sampling with that round's weights
  lr          one warmup + cosine schedule over all rounds (--schedule-offset / --schedule-steps)
  recipe      mentor's v0.3 flags --recency --inst-context --sampled-softmax (--recipe default to drop)

A weights file is a TSV: part, claim, weight (one line per training-pool claim; 1.0 = as often as
uniform). Training picks a part in proportion to its claims' weight sum, a claim in it by weight and a
decision in the claim uniformly (the 11/16-night ai-fol patch, --weights). This is Hao's format: the
agent's output each round is such a table.

  --method uniform   every weight 1 (mentor's training on the same schedule: the all-data baseline)
  --method random    each round a random rule: a random attribute of the claim tags, a random quantile
                     threshold and side; claims on that side get --factor (5) times the weight of the
                     rest; mixed with uniform as  w = (1-share)*1 + share*N*rule/sum(rule), share =
                     --share. Same form as the agent's rules + allocation, but no information
  --method weights   DIR/round{r}.tsv[.gz], written before round r by the agent (or a preset or the
                     decision-tree baseline); checked: pool claims only, finite, >= 0, not all zero

Needs the 11/16-night ai-fol patch (patches/aifol-1116.patch). Anything after `--` goes to
aifol.train.supervised (e.g. --batch 16 --eval-parts 2).

  python curriculum_full.py --aifol ~/repos/ai-fol-main --traces TRACES --split split.tsv.gz \\
      --tags claims_tags.csv.gz --method random --seed 0 --run ~/runs/w_random_s0 \\
      [--round0 ~/runs/w_round0_s0/round0/model.pt] [--device cuda:0] [-- --eval-parts 2]

Writes RUN/round{r}/ (mentor's run directory), RUN/round{r}_weights.tsv.gz and RUN/history.json.
Rounds whose model.pt exists are skipped, so an interrupted run resumes.
"""
import argparse, csv, gzip, json, math, os, random, shutil, subprocess, sys
from pathlib import Path

RECIPE = ['--recency', '--inst-context', '--sampled-softmax']   # mentor's v0.3 (bench/policy.md)
# Numeric claim tags a random rule may use (static: known before training; same table the agent sees).
NUMERIC = ['decisions', 'inst', 'cite', 'cut', 'split', 'tree_depth', 'root_width', 'max_width',
           'lemmas_cited', 'synthetic_cites', 'min_lemma_freq', 'part_depth']

ap = argparse.ArgumentParser()
ap.add_argument('--aifol', required=True)
ap.add_argument('--traces', required=True)
ap.add_argument('--split', required=True)
ap.add_argument('--tags', help='claims_tags.csv(.gz); needed by --method random')
ap.add_argument('--method', required=True, choices=['uniform', 'random', 'weights'])
ap.add_argument('--weights-dir', help='--method weights: directory of round{r}.tsv[.gz]')
ap.add_argument('--run', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--rounds', type=int, default=8)
ap.add_argument('--round0-steps', type=int, default=2000)
ap.add_argument('--steps', type=int, default=2000, help='per round after round 0')
ap.add_argument('--share', type=float, default=0.5, help='--method random: share of the rule (rest uniform)')
ap.add_argument('--factor', type=float, default=5.0, help='--method random: weight of the chosen side')
ap.add_argument('--warmup', type=int, default=500)
ap.add_argument('--no-recipe', action='store_true', help='mentor defaults instead of the v0.3 flags')
ap.add_argument('--round0', help='an existing round-0 checkpoint (same seed, same protocol) to start from')
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--python', default=None)
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != '--']

run = Path(a.run)
run.mkdir(parents=True, exist_ok=True)
py = a.python or str(Path(a.aifol) / '.venv' / 'bin' / 'python')
env = dict(os.environ, AIFOL_SPLIT=str(Path(a.split).resolve()), AIFOL_SPLIT_COLUMN='agent_split')
# On a 16 GB card the caching allocator fragments (sub-DAGs of 1-2.5e5 nodes vary per batch), VRAM fills
# and the driver spills to system memory: 30-77 s per step instead of ~1.6 s (Windows, 11/16).
env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
total = a.round0_steps + a.rounds * a.steps
recipe = [] if a.no_recipe else RECIPE

# The pool: agent_split train claims that ran ok and have decisions (96,452; Hao's `pool` table).
opener = lambda p: gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p)
train = set()
with opener(a.split) as f:
    for r in csv.DictReader(f, delimiter='\t'):
        if r['agent_split'] == 'train' and r['outcome'] == 'ok':
            train.add((r['part'], r['claim']))
tags = {}
if a.tags:
    with opener(a.tags) as f:
        for r in csv.DictReader(f):
            if (r['part'], r['claim']) in train and r['decisions'] not in ('', '0'):
                tags[(r['part'], r['claim'])] = r
    pool = sorted(tags)
else:
    pool = sorted(train)   # without tags the zero-decision claims stay in; training ignores them
N = len(pool)
print(f'pool: {N} claims; {a.method}, {a.rounds} rounds x {a.steps} steps (+{a.round0_steps}), '
      f'recipe {recipe or "mentor defaults"}', flush=True)
if a.method == 'random' and not tags:
    sys.exit('--method random needs --tags')

hist_path = run / 'history.json'
hist = json.loads(hist_path.read_text()) if hist_path.exists() else {'args': vars(a), 'extra': extra, 'rounds': []}


def write_weights(path, w):
    with gzip.open(path, 'wt') as f:
        f.write('part\tclaim\tweight\n')
        for (p, c), x in zip(pool, w):
            f.write(f'{p}\t{c}\t{x:.6g}\n')


def weight_stats(w):
    s, s2 = sum(w), sum(x * x for x in w)
    return {'max': max(w), 'min': min(w), 'effective_claims': round(s * s / s2), 'n_positive': sum(x > 0 for x in w)}


def random_rule(r):
    rng = random.Random(a.seed * 1000 + r)
    while True:
        if rng.random() < 0.15:   # categorical: one origin class
            origins = sorted({t['origin'] for t in tags.values()})
            o = rng.choice(origins)
            side = [tags[k]['origin'] == o for k in pool]
            rule = f"origin = '{o}'"
        else:
            col = rng.choice(NUMERIC)
            vals = sorted(float(tags[k][col] or 0) for k in pool)
            q = rng.uniform(0.1, 0.9)
            thr = vals[int(q * (N - 1))]
            up = rng.random() < 0.5
            side = [(float(tags[k][col] or 0) > thr) == up for k in pool]
            rule = f"{col} {'>' if up else '<='} {thr:g} (quantile {q:.2f})"
        n = sum(side)
        if 200 <= n <= N - 200:   # Hao's rule check: at least 200 claims weighted; not all equal
            break
    raw = [a.factor if s else 1.0 for s in side]
    tot = sum(raw)
    w = [(1 - a.share) + a.share * N * x / tot for x in raw]
    return w, {'rule': rule, 'n_chosen': n, 'factor': a.factor, 'share': a.share}


def read_weights_file(r):
    d = Path(a.weights_dir)
    src = next((p for p in (d / f'round{r}.tsv.gz', d / f'round{r}.tsv') if p.exists()), None)
    if src is None:
        sys.exit(f'round {r}: waiting for {d}/round{r}.tsv[.gz] (written after round {r - 1})')
    got = {}
    with opener(src) as f:
        for i, line in enumerate(f):
            cols = line.rstrip('\n').split('\t')
            try:
                x = float(cols[2])
            except (ValueError, IndexError):
                assert i == 0, f'{src}: line {i + 1}: {line!r}'
                continue
            assert x >= 0 and math.isfinite(x), f'{src}: bad weight on line {i + 1}'
            got[(cols[0], cols[1])] = x
    bad = [k for k in got if k not in train]
    assert not bad, f'{src}: {len(bad)} claims not in the training pool, e.g. {bad[:3]}'
    w = [got.get(k, 0.0) for k in pool]
    assert sum(w) > 0 and len(set(w)) >= 1, f'{src}: no positive weight'
    return w, {'source': str(src)}


def last_eval(d):
    f = d / 'eval.jsonl'
    return json.loads(f.read_text().splitlines()[-1]) if f.exists() and f.read_text().strip() else None


def train_round(r, steps, offset, init, weights):
    d = run / f'round{r}'
    if (d / 'model.pt').exists():
        print(f'round {r}: done already', flush=True)
        return d
    if d.exists():
        shutil.rmtree(d)   # an interrupted round starts over
    cmd = [py, '-m', 'aifol.train.supervised', '--traces', a.traces, '--run', str(d), '--device', a.device,
           '--steps', str(steps), '--seed', str(a.seed * 1000 + r), '--warmup', str(a.warmup),
           '--eval-every', str(steps), '--schedule-offset', str(offset), '--schedule-steps', str(total),
           '--weights', str(weights)] + recipe
    if init:
        cmd += ['--init', str(init)]
    cmd += extra
    print(f'round {r}: ' + ' '.join(cmd), flush=True)
    d.mkdir(parents=True)
    with open(d / 'train.out', 'w') as out:
        rc = subprocess.run(cmd, cwd=a.aifol, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (d / 'model.pt').exists():
        sys.exit(f'round {r} failed (exit {rc}); see {d}/train.out')
    return d


def record(r, d, info, w):
    hist['rounds'] = [x for x in hist['rounds'] if x['round'] != r]
    hist['rounds'].append({'round': r, **info, 'weights': weight_stats(w), 'eval': last_eval(d)})
    hist['rounds'].sort(key=lambda x: x['round'])
    hist_path.write_text(json.dumps(hist, indent=1))


ones = [1.0] * N

# Round 0 (uniform; shared by every method with this seed).
d0 = run / 'round0'
w0 = run / 'round0_weights.tsv.gz'
if not w0.exists():
    write_weights(w0, ones)
if a.round0 and not (d0 / 'model.pt').exists():
    d0.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.round0, d0 / 'model.pt')
    src = Path(a.round0).parent
    for f in ('eval.jsonl', 'log.jsonl', 'args.json'):
        if (src / f).exists():
            shutil.copy(src / f, d0 / f)
    print(f'round 0: copied {a.round0}', flush=True)
    args0 = json.loads((d0 / 'args.json').read_text()) if (d0 / 'args.json').exists() else {}
    if args0 and (args0.get('recency') == 'True') != bool(recipe):
        sys.exit(f'{a.round0} was trained with recency={args0.get("recency")}, this run uses recipe {recipe}')
train_round(0, a.round0_steps, 0, None, w0)
record(0, d0, {'method': 'uniform'}, ones)

for r in range(1, a.rounds + 1):
    offset = a.round0_steps + (r - 1) * a.steps
    prev = run / f'round{r - 1}' / 'model.pt'
    wp = run / f'round{r}_weights.tsv.gz'
    if a.method == 'uniform':
        w, info = ones, {}
    elif a.method == 'random':
        w, info = random_rule(r)
    else:
        w, info = read_weights_file(r)
    if not wp.exists():
        write_weights(wp, w)
    d = train_round(r, a.steps, offset, prev, wp)
    record(r, d, {'method': a.method, **info}, w)
    print(f'round {r}: {json.dumps(info)} eval {json.dumps((last_eval(d) or {}).get("all"))}', flush=True)

print(f'done: {run}/round{a.rounds}/model.pt', flush=True)
