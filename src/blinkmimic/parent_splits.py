"""Deterministic grouped splits for the released five-task manifest."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .box_carry import resolve_parent_captures, verify_disjoint_parent_splits, parse_has_box


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def build(root):
    path = Path(root) / "manifest.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    parents, stats = resolve_parent_captures(path)
    groups = defaultdict(Counter)
    empty, loaded = set(), set()
    for r in rows:
        p = parents[r["clip_npz"]]
        groups[p][r["stage"][:2]] += 1
        if r["stage"].startswith("05"):
            (loaded if parse_has_box(r) else empty).add(p)
    if (len(rows), len(groups), len(empty), len(loaded)) != (1062, 219, 4, 16):
        raise ValueError(f"unexpected release manifest {stats}")
    ordered = sorted(groups, key=lambda p: digest([0, p]))
    walks = [p for p in ordered if groups[p]["04"] and p not in empty]
    stand = [p for p in ordered if p in empty]
    carry = [p for p in ordered if p in loaded]
    totals = Counter(r["stage"][:2] for r in rows)
    folds = []
    for i in range(4):
        pool = set(ordered)
        assignment = {}
        for side, j in (("test", i), ("val", (i+1) % 4)):
            picks = [stand[j], *carry[2*j:2*j+2]]
            for run in (True, False):
                candidates = [p for p in walks if ("run" in p.lower()) == run and p in pool]
                candidates.sort(key=lambda p: (("back" in p.lower()) != (run == bool(j % 2)), digest([j, p])))
                picks.append(candidates[0])
            pool.difference_update(picks)
            counts = sum((groups[p] for p in picks), Counter())
            while len(picks) < 22:
                def cost(p):
                    return sum(((counts[k]+groups[p][k])/totals[k]-.1)**2 for k in ("01","02","03")), digest([i,side,p])
                p = min((p for p in pool if not groups[p]["04"] and not groups[p]["05"]), key=cost)
                counts.update(groups[p])
                pool.remove(p)
                picks.append(p)
            assignment.update(dict.fromkeys(picks, side))
        assignment.update(dict.fromkeys(pool, "train"))
        folds.append(assignment)
    return dict(version=1, seed=0, manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), folds=folds)


def partition(root, file, fold):
    plan = json.loads(Path(file).read_text())
    if plan != build(root):
        raise ValueError("split or manifest does not match the audited parent partition")
    parents, _ = resolve_parent_captures(Path(root)/"manifest.csv")
    assignment = plan["folds"][fold]
    splits = {k: assignment[p] for k, p in parents.items()}
    verify_disjoint_parent_splits({s: [k for k in splits if splits[k] == s] for s in set(splits.values())}, parents)
    return splits, digest([plan["manifest_sha256"], assignment])


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(build(args.root), indent=2, sort_keys=True)+"\n")
    for i in range(4):
        print(i, Counter(partition(args.root, args.out, i)[0].values()))
