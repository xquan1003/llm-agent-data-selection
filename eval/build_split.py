"""Grouped train/test split for the self-generated Isabelle/ZF corpus (11/16).

mentor's split (aifol.data.examples.held_out) hashes each claim on its own. Most claims are
translator helpers (MEET_, BETA_, CLASS_, ...) that are pieces of one Isabelle theorem's proof, so a
held-out theorem's private helpers usually stay in training. Here a theorem and its private helpers
go to the same side:

1. Edges: claim A cites claim B when A's proof text (NAME.fol.proof) has `use B` or `schema_inst B`;
   base axioms/definitions are not claims and are skipped. Names are unique across parts.
2. Groups: an Isabelle-named claim (origin NAMED) belongs to the group of its fact, i.e. its name
   without a trailing ".N" (Foo.intros.1, Foo.intros.2 -> Foo.intros).
3. Owners: from every named group, follow citations through helpers only (stop at named claims and
   at DEF_* facts about definitions, which are shared by design). A helper reached from exactly one
   named group is private to it; from two or more, shared; from none, an orphan.
4. Test: named groups with crc32(group) % 20 == 0 (column bucket = 0), each with all its private helpers. Shared,
   orphan and DEF_* claims always train. A test claim's statement may still be cited by later
   proofs, as in mentor's setup; only its proof is unseen.

Columns mentor_split (mentor's per-claim hash), our_split (grouped test), bucket, and agent_split
(train / diag / select / test: buckets 1, 2, 0 of the grouped split, for the agent curriculum).

  python build_split.py --traces DIR --out split.tsv [--every 20]
"""
import argparse, re, zlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.ipc as ipc

ap = argparse.ArgumentParser()
ap.add_argument('--traces', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--every', type=int, default=20)
a = ap.parse_args()

HELPER = re.compile(r'(?:^|\.)([A-Z]+)_[0-9a-f]{8,}')
SUFFIX = re.compile(r'_(UNFOLD|CLASS|AGREE|TOTAL|FUNC|UNIQ|LIFT|AXIOM|DEF)$')


def origin(name):
    m = HELPER.search(name)
    if m:
        return m.group(1)
    m = SUFFIX.search(name)
    return 'DEF_' + m.group(1) if m else 'NAMED'


def read(path):
    with open(path, 'rb') as f:
        return ipc.open_file(f).read_all()


D = Path(a.traces)
parts = [l.split(':')[0].strip() for l in open(D / 'parts') if l.strip()]

# Pass 1: every claim and its part.
info = {}                                   # name -> (part, outcome, decisions)
for p in parts:
    c = read(D / p / 'claims.arrow').to_pydict()
    for n, o, k in zip(c['name'], c['outcome'], c['decisions']):
        assert n not in info, f'duplicate claim name {n}'
        info[n] = (p, o, k)

# Pass 2: citation edges between claims, read from the proof text (`use B`, `schema_inst B`).
# The traces are not enough: extract's compact translation drops some uses, and schema instances
# appear there only as synthetic lemmas without the schema's name.
cites = defaultdict(set)
cross = Counter()
STEP = re.compile(r'= (?:use|schema_inst) ([^\s{]+)')
for p in parts:
    cur = None
    with open(D / f'{p}.fol.proof') as f:
        for line in f:
            if line.startswith('proof '):
                cur = line[6:].rstrip().rstrip(':').replace('"', '')   # FOL."excluded_middle" -> FOL.excluded_middle
                continue
            if ' = use ' not in line and ' = schema_inst ' not in line:
                continue
            m = STEP.search(line)
            b = m.group(1).replace('"', '')
            assert cur in info, cur
            if b in info and b != cur:
                if b not in cites[cur]:
                    cross['same part' if info[b][0] == p else 'other part'] += 1
                cites[cur].add(b)
print('citation edges', dict(cross))

org = {n: origin(n) for n in info}
group_of = {n: re.sub(r'\.\d+$', '', n) for n in info if org[n] == 'NAMED'}

# Pass 3: owners of helpers.
users = defaultdict(set)
for t, g in group_of.items():
    seen, stack = set(), [b for b in cites[t] if org[b] != 'NAMED' and not org[b].startswith('DEF_')]
    while stack:
        h = stack.pop()
        if h in seen:
            continue
        seen.add(h)
        users[h].add(g)
        stack += [b for b in cites[h] if b not in seen and org[b] != 'NAMED' and not org[b].startswith('DEF_')]

rows = {}
for n, (p, o, k) in info.items():
    if org[n] == 'NAMED':
        kind, g = 'named', group_of[n]
    elif org[n].startswith('DEF_'):
        kind, g = 'def', n
    elif len(users[n]) == 1:
        kind, g = 'private', next(iter(users[n]))
    elif users[n]:
        kind, g = 'shared', n
    else:
        kind, g = 'orphan', n
    rows[n] = (kind, g)

test_groups = {g for n, g in group_of.items() if zlib.crc32(g.encode()) % a.every == 0}
with open(a.out, 'w') as f:
    f.write('part\tclaim\torigin\toutcome\tdecisions\tgroup_kind\tgroup\tn_users\tmentor_split\tour_split\tbucket\tagent_split\n')
    for n, (p, o, k) in info.items():
        kind, g = rows[n]
        ours = 'test' if kind in ('named', 'private') and g in test_groups else 'train'
        mentor = 'test' if zlib.crc32(f'{p}/{n}'.encode()) % 20 == 0 else 'train'
        # bucket: crc32(group) % every for named groups and their private helpers (0 = test); carve
        # more grouped splits (diagnosis, selection) from other buckets. Empty for claims that always train.
        bucket = zlib.crc32(g.encode()) % a.every if kind in ('named', 'private') else ''
        # agent_split (Hao's plan, 4.2): bucket 0 test, 1 diag(nosis), 2 select(ion), the rest train.
        agent = {0: 'test', 1: 'diag', 2: 'select'}.get(bucket, 'train') if bucket != '' else 'train'
        f.write(f'{p}\t{n}\t{org[n]}\t{o}\t{k}\t{kind}\t{g}\t{len(users[n])}\t{mentor}\t{ours}\t{bucket}\t{agent}\n')

# Checks.
test = {n for n, (kind, g) in rows.items() if kind in ('named', 'private') and g in test_groups}
for n in test:                               # every private helper of a test group is test
    assert rows[n][1] in test_groups
for n, (kind, g) in rows.items():
    if kind == 'private' and g in test_groups:
        assert n in test
print('named groups', len(set(group_of.values())), 'test groups', len(test_groups))
print('group kinds', dict(Counter(k for k, _ in rows.values())))
print('test claims', len(test), 'named', sum(org[n] == 'NAMED' for n in test))
