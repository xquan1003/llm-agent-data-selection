"""Search every test (or diag / select) claim of a split with one policy, part by part, and sum up (11/16).

Runs mentor's `python -m aifol.search.run --claims held-out` on each part that has test claims, with
AIFOL_SPLIT set so that "held-out" means the split's test claims (needs the 11/16 ai-fol patch:
patches/aifol-1116.patch, and a rebuilt _core).
Parts run --jobs at a time; memory, not GPU, is the limit (a part's library is 1-4 GB, a search
2-5 GB at the median, more for the largest proofs).

  python eval_test.py --aifol ~/repos/ai-fol-main --unit UNIT --split split.tsv.gz \
      --column our_split [--value test] --policy run/ckpt.pt --budget 10000 --out evals/NAME [--jobs 4] [--device cuda:0]

Output: OUT/parts/PART.csv and .log per part, OUT/claims.csv (all), OUT/summary.txt: proved / searched,
over all test claims and over Isabelle-named theorems only (origin NAMED), per session.
"""
import argparse, csv, gzip, os, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--aifol', required=True)
ap.add_argument('--unit', required=True)
ap.add_argument('--split', required=True)
ap.add_argument('--column', default='our_split', help='our_split (grouped), mentor_split (hash) or agent_split')
ap.add_argument('--value', default='test', help='which claims of the column to search: test, or diag / select of agent_split')
ap.add_argument('--policy', required=True, help='a checkpoint, or uniform')
ap.add_argument('--budget', type=int, default=10000)
ap.add_argument('--out', required=True)
ap.add_argument('--jobs', type=int, default=4)
ap.add_argument('--parallel', type=int, default=16, help='searches at once inside one part')
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--python', default=None, help='default: AIFOL/.venv/bin/python')
ap.add_argument('--parts', default=None, help='comma-separated parts: search only these (a timing pilot)')
ap.add_argument('--search-args', default='', help='extra arguments for aifol.search.run, e.g. "--prior 4,1,2 --prior-dedup" (11/29)')
a = ap.parse_args()

opener = gzip.open if a.split.endswith('.gz') else open
origin, test = {}, defaultdict(list)
with opener(a.split, 'rt') as f:
    for r in csv.DictReader(f, delimiter='\t'):
        if r[a.column] == a.value and r['outcome'] != 'not a claim':
            test[r['part']].append(r['claim'])
            origin[(r['part'], r['claim'])] = r['origin']
if a.parts:
    keep = set(a.parts.split(','))
    test = defaultdict(list, {p: cs for p, cs in test.items() if p in keep})
parts =[l.split(':')[0].strip() for l in open(Path(a.unit) / 'parts') if l.strip() and l.split(':')[0].strip() in test]
out = Path(a.out)
(out / 'parts').mkdir(parents=True, exist_ok=True)
py = a.python or str(Path(a.aifol) / '.venv' / 'bin' / 'python')
# The runtime searches every held-out claim of a part; hand it exactly the chosen ones.
sel = out / 'searched.tsv'
with open(sel, 'w') as f:
    f.write('part\tclaim\teval\n')
    for p, cs in test.items():
        f.writelines(f'{p}\t{c}\ttest\n' for c in cs)
env = dict(os.environ, AIFOL_SPLIT=str(sel.resolve()), AIFOL_SPLIT_COLUMN='eval')
print(f'{a.column}={a.value}: {sum(len(test[p]) for p in parts)} claims in {len(parts)} parts; policy {a.policy}, budget {a.budget}', flush=True)


def one(p):
    csv_path, log = out / 'parts' / f'{p}.csv', out / 'parts' / f'{p}.log'
    if csv_path.exists():
        return p, 'cached'
    cmd = [py, '-m', 'aifol.search.run', '--unit', a.unit, '--part', p, '--policy', a.policy,
           '--budget', str(a.budget), '--claims', 'held-out', '--parallel', str(a.parallel),
           '--device', a.device, '--csv', str(csv_path) + '.tmp'] + a.search_args.split()
    t0 = time.time()
    with open(log, 'w') as lf:
        rc = subprocess.run(cmd, cwd=a.aifol, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc == 0:
        os.replace(str(csv_path) + '.tmp', csv_path)
    return p, f'exit {rc}, {len(test[p])} claims, {time.time() - t0:.0f} s'


with ThreadPoolExecutor(a.jobs) as ex:
    for p, status in ex.map(one, parts):
        print(f'  {p}: {status}', flush=True)

rows = []
for p in parts:
    f = out / 'parts' / f'{p}.csv'
    if f.exists():
        rows += list(csv.DictReader(open(f)))
missing = [p for p in parts if not (out / 'parts' / f'{p}.csv').exists()]
with open(out / 'claims.csv', 'w', newline='') as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['origin'])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, origin=origin.get((r['part'], r['claim']), '')))

lines = [f'policy {a.policy}, budget {a.budget}, split {a.split} ({a.column} = {a.value})',
         f'parts {len(parts) - len(missing)} of {len(parts)} done' + (f'; FAILED: {missing}' if missing else '')]
ok = lambda r: r['checked'] == '1'
named = [r for r in rows if origin.get((r['part'], r['claim'])) == 'NAMED']
lines.append(f'all test claims: {sum(map(ok, rows))} / {len(rows)} proved and checked')
lines.append(f'named theorems:  {sum(map(ok, named))} / {len(named)}')
by = defaultdict(Counter)
for r in named:
    s = r['part'].split('.')[0]
    by[s]['n'] += 1
    by[s]['ok'] += ok(r)
lines += [f'  {s}: {c["ok"]} / {c["n"]}' for s, c in sorted(by.items())]
expected = sum(len(test[p]) for p in parts)
if len(rows) != expected:
    lines.append(f'note: searched {len(rows)} of {expected} test claims (claims that restate a lemma are skipped by the runtime)')
(out / 'summary.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
