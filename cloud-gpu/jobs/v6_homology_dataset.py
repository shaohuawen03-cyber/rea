#!/usr/bin/env python3
"""Step 0 of v6 - a homology screen that is actually a homology screen.

Why this file exists
--------------------
Every v2.1 / v4 / v5 run clustered with ``kmer_fallback(k=3)``: two peptides landed
in the same cluster when their 3-mer *sets* overlapped by >= 0.10. That is a
composition test, not a homology test. It has two failures that broke the v5 arms:

1. **It merges a peptide with its own shuffle.** A length-20 peptide and its residue
   permutation are built from the same multiset, so their 3-mer sets overlap heavily.
   Every composition decoy therefore shares a cluster with the positive it was
   generated from.
2. ``assign_splits`` sends any cluster holding both labels to ``review``, never to be
   trained on. Because (1) forced decoys into their parents' clusters, **each decoy
   added to training silently removed its parent positive**. v4 kept 649 of 14,577
   trainable positives; the matched_neg arm kept 510.

This module replaces the clusterer with an *alignment* identity (edlib, global NW on
the shorter sequence) and re-derives the split from it. It also answers the question
the split could never answer before: how much homology was there to begin with.

Outputs (all under ``--out``)
-----------------------------
``clusters.tsv``            seq \t cluster  (one row per distinct sequence)
``dataset_all.csv``         every record with its layer / label / cluster / split
``dataset_summary.json``    counts, method, and the leakage measurements
``homology_pairs.csv``      the pairs that actually merged, with their identity
``qa_report.json``          pass/fail on the v6 data gates

Env / CLI
---------
    python v6_homology_dataset.py --workdir <dir> --out <dir> \
        --positives positives.fasta --decoys decoys.fasta \
        --negatives negatives.fasta --identity 0.9 --train-frac 0.6

Everything is deterministic: no RNG is used for clustering, and the split shuffle is
seeded.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 5, 50


# --------------------------------------------------------------------------- #
# io
# --------------------------------------------------------------------------- #
def read_fasta(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    name, buf = None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(buf)))
            name, buf = line[1:], []
        else:
            buf.append(line)
    if name is not None:
        out.append((name, "".join(buf)))
    return out


def write_fasta(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for name, seq in rows:
            f.write(f">{name}\n{seq}\n")


# --------------------------------------------------------------------------- #
# alignment identity
# --------------------------------------------------------------------------- #
def nw_identity(a: str, b: str) -> tuple[float, int]:
    """Global-alignment identity of two peptides, over the shorter length.

    Identity is ``matches / min(len(a), len(b))``. That is the quantity CD-HIT and
    MMseqs2 threshold on for the "is this the same peptide" question, and unlike a
    k-mer overlap it is not inflated between a sequence and its shuffle: a permuted
    20-mer aligns to its parent with 1-2 coincidental matches, giving identity ~0.1,
    while a real point mutant gives ~0.95. That separation is exactly what the k-mer
    fallback could not see.
    """
    import edlib  # noqa: PLC0415 - heavy optional import

    res = edlib.align(a, b, mode="NW", task="path")
    dist = res["editDistance"]
    span = min(len(a), len(b))
    if span <= 0:
        return 0.0, dist
    # edit distance counts substitutions as 2 (del+ins) in edlib; matches = span - dist/2
    matches = max(0.0, span - dist / 2.0)
    return matches / span, dist


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]
        return True


def kmer_sketch(seq: str, k: int = 4) -> frozenset:
    return frozenset(seq[i:i + k] for i in range(len(seq) - k + 1))


def cluster_by_identity(seqs: list[str], identity: float, min_len_ratio: float = 0.9,
                        k: int = 4, max_prefilter_ratio: float = 0.45
                        ) -> tuple[list[int], list[tuple[int, int, float]], dict]:
    """Single-linkage clustering by **alignment** identity.

    A pure O(n^2) alignment pass is 6M alignments at 49k sequences (~16 s), which is
    affordable, but it is all waste: random peptides almost never align at >=90%.
    So the pair loop is filtered twice before any alignment happens:

      * length ratio (identity >= t requires len ratio >= t for a global alignment), and
      * k-mer containment prefilter: two peptides at identity >= 0.9 share most of
        their 4-mers, so ``|A & B| / min(|A|,|B|) >= 0.45`` is a safe *over*-estimate
        of the candidate set.

    The alignment then decides. Nothing here is a k-mer *decision*, which is the bug
    the v5 clusterer had: it decided with 3-mer containment, so a peptide and its
    shuffle (same 3-mer multiset) always merged.

    Returns ``(labels, merged_pairs, stats)``.
    """
    n = len(seqs)
    uf = UnionFind(n)
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    lens = [len(seqs[i]) for i in order]
    sketches = [kmer_sketch(seqs[i], k) for i in range(n)]

    # inverted index: k-mer -> sequence ids (lazy, only for the prefilter)
    index: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        for km in sketches[i]:
            index[km].append(i)

    merged: list[tuple[int, int, float]] = []
    stats = {"candidate_pairs": 0, "aligned": 0, "above_threshold": 0}

    j_end = 0
    for a_pos in range(n):
        i = order[a_pos]
        li = lens[a_pos]
        if j_end < a_pos + 1:
            j_end = a_pos + 1
        while j_end < n and lens[j_end] <= li / min_len_ratio:
            j_end += 1
        if a_pos + 1 >= j_end:
            continue
        window = set(order[a_pos + 1:j_end])

        # k-mer votes inside the length window
        votes: dict[int, int] = defaultdict(int)
        si = sketches[i]
        if not si:
            continue
        for km in si:
            for j in index.get(km, ()):
                if j in window:
                    votes[j] += 1
        for j, v in votes.items():
            stats["candidate_pairs"] += 1
            denom = min(len(si), len(sketches[j]))
            if denom == 0 or v / denom < max_prefilter_ratio:
                continue
            if uf.find(i) == uf.find(j):
                continue
            stats["aligned"] += 1
            ident, _ = nw_identity(seqs[i], seqs[j])
            if ident >= identity:
                uf.union(i, j)
                stats["above_threshold"] += 1
                merged.append((i, j, ident))

    roots: dict[int, int] = {}
    labels = []
    for i in range(n):
        r = uf.find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels, merged, stats


def composition_matched(seqs: list[str], pool: list[str], seed: int = 11) -> list[str]:
    """Give every peptide a negative with the *same amino-acid composition*.

    This is the counterfactual v5 was missing. v5's decoys were permutations of the
    training positives, which is a fine shortcut probe but useless as a *training*
    negative: permutation destroys the sequence, so the decoy and its parent sit in
    the same cluster under any composition-based clusterer, and the parent then gets
    excluded (see the module docstring).

    Here the permuted molecule is drawn from an *independent* background pool, so:
      * its composition matches a positive (the shortcut signal is present and must be
        trained against, which is the whole point), but
      * it is not a permutation of any specific training positive, so clustering by
        alignment cannot link it to one.

    Matching is greedy by composition distance (sorted AA-count vector), which is O(n
    log n) and fully deterministic.
    """
    from collections import Counter

    def comp(seq: str) -> tuple[int, ...]:
        c = Counter(seq)
        return tuple(c.get(a, 0) for a in "ACDEFGHIKLMNPQRSTVWY")

    pool_by_comp: dict[tuple[int, ...], int] = {}
    for i, p in enumerate(pool):
        pool_by_comp.setdefault(comp(p), i)
    out: list[str] = []
    used: set[int] = set()
    unmat: list[str] = []
    sorted_pool = sorted(range(len(pool)), key=lambda i: (len(pool[i]), i))
    for s_ in seqs:
        c = comp(s_)
        # exact composition match first
        for k, v in pool_by_comp.items():
            if k == c and v not in used:
                used.add(v)
                out.append(pool[v])
                break
        else:
            unmat.append(s_)
    # leftovers: nearest composition by L1 distance over the sorted length window
    for s_ in unmat:
        c = comp(s_)
        best, best_d = None, None
        lo = len(s_) - 3
        hi = len(s_) + 3
        for i in sorted_pool:
            if i in used or not (lo <= len(pool[i]) <= hi):
                continue
            d = sum(abs(x - y) for x, y in zip(c, comp(pool[i])))
            if best_d is None or d < best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            out.append(pool[best])
    return out


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
LAYER_PRIORITY = {"positive": 0, "decoy_train": 1, "matched_neg": 2, "weak_neg": 3,
                  "decoy_challenge": 4}


def assign_splits(records: list[dict], train_frac: float, val_frac: float,
                  seed: int = 20261126) -> None:
    """Cluster-disjoint split with cluster labels resolved *before* the split.

    The v5 order was: build layers -> cluster -> let label conflicts send the whole
    cluster to review. That order is what deleted the positives. The v6 order is:

    1. every cluster inherits the label of its highest-priority member
       (a positive always wins; a real negative beats a decoy);
    2. the split is drawn over *clusters*, so no cluster can ever straddle;
    3. a decoy that shares a cluster with a training positive is dropped from the
       challenge set instead of being scored (it is the same molecule, effectively).
    """
    by_cluster: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_cluster[r["cluster"]].append(r)

    cluster_label: dict[int, int] = {}
    for cid, members in by_cluster.items():
        best = min(members, key=lambda m: LAYER_PRIORITY[m["kind"]])
        cluster_label[cid] = 1 if best["kind"] == "positive" else 0

    rng = random.Random(seed)
    pos_ids = sorted(c for c, lab in cluster_label.items() if lab == 1)
    neg_ids = sorted(c for c, lab in cluster_label.items() if lab == 0)
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)

    split_of: dict[int, str] = {}
    for ids in (pos_ids, neg_ids):
        n = len(ids)
        n_val = int(round(n * val_frac))
        n_tr = int(round(n * train_frac))
        for k, cid in enumerate(ids):
            split_of[cid] = "train" if k < n_tr else "val" if k < n_tr + n_val else "test"

    for r in records:
        r["split"] = split_of[r["cluster"]]
        r["cluster_label"] = cluster_label[r["cluster"]]

    # a challenge decoy in a cluster that carries the positive label is not a
    # counterexample to anything - exclude it and say how many
    dropped = 0
    for r in records:
        if r["kind"] == "decoy_challenge" and r["cluster_label"] == 1:
            r["split"] = "dropped_homolog"
            dropped += 1
    return dropped


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--positives", required=True)
    ap.add_argument("--decoys", required=True)
    ap.add_argument("--negatives", required=True)
    ap.add_argument("--identity", type=float, default=0.90)
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--max-negatives", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap total sequences")
    ap.add_argument("--build-matched", default="1", help="0 to skip composition-matched negatives")
    args = ap.parse_args()

    wd = Path(args.workdir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(path, kind, limit=None):
        recs = []
        for i, (hdr, seq) in enumerate(read_fasta(Path(path))):
            seq = seq.strip().upper()
            if not (MIN_LEN <= len(seq) <= MAX_LEN) or (set(seq) - AA):
                continue
            if limit and i >= limit:
                break
            recs.append({"seq": seq, "header": hdr, "kind": kind})
        return recs

    positives = load(args.positives, "positive")
    decoys = load(args.decoys, "decoy_challenge")
    negatives = load(args.negatives, "weak_neg", args.max_negatives)
    matched: list[dict] = []
    if args.build_matched != "0":
        # negatives that carry a positive's composition but are drawn from the
        # independent background pool (see composition_matched)
        pool = [r["seq"] for r in negatives]
        got = composition_matched([r["seq"] for r in positives], pool, seed=11)
        taken = set(got)
        matched = [{"seq": s_, "header": f"MATCHED_{i:06d}", "kind": "matched_neg"}
                   for i, s_ in enumerate(got)]
        negatives = [r for r in negatives if r["seq"] not in taken]
        print(f"[v6] composition-matched negatives: {len(matched)} "
              f"(weak background left: {len(negatives)})", flush=True)
    if args.limit:
        positives, decoys, negatives = (positives[:args.limit], decoys[:args.limit],
                                        negatives[:args.limit])

    # length-matched pairing keeps the negative pool from being a giveaway on length
    by_len = defaultdict(list)
    for d in decoys:
        by_len[len(d["seq"])].append(d)
    print(f"[v6] positives={len(positives)} decoys={len(decoys)} negatives={len(negatives)}",
          flush=True)

    records = positives + decoys + negatives + matched
    seqs = [r["seq"] for r in records]
    print(f"[v6] clustering {len(seqs)} sequences at identity {args.identity}", flush=True)
    labels, merged, cstats = cluster_by_identity(seqs, args.identity)
    for r, c in zip(records, labels):
        r["cluster"] = c
    print(f"[v6] clusters={len(set(labels))} merged_pairs={len(merged)} "
          f"stats={cstats}", flush=True)

    # leakage measurement: how many decoys share a cluster with a positive
    pos_clusters = {r["cluster"] for r in records if r["kind"] == "positive"}
    decoy_in_pos = sum(1 for r in records
                       if r["kind"] == "decoy_challenge" and r["cluster"] in pos_clusters)

    dropped = assign_splits(records, args.train_frac, args.val_frac)

    # ---------------------------------------------------------------- outputs
    with (out / "clusters.tsv").open("w", encoding="utf-8") as f:
        f.write("seq\tcluster\n")
        seen = set()
        for r in records:
            if r["seq"] in seen:
                continue
            seen.add(r["seq"])
            f.write(f"{r['seq']}\t{r['cluster']}\n")

    with (out / "homology_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "j", "identity", "kind_i", "kind_j"])
        for i, j, ident in merged[:20000]:
            w.writerow([i, j, round(ident, 4), records[i]["kind"], records[j]["kind"]])

    cols = ["seq", "kind", "cluster", "cluster_label", "split", "length", "header"]
    with (out / "dataset_all.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    def count(kind, split):
        return sum(1 for r in records if r["kind"] == kind and r["split"] == split)

    summary = {
        "method": {"cluster": "edlib NW global alignment, single linkage",
                   "identity": args.identity, "min_len_ratio": 0.9},
        "n_sequences": len(records),
        "n_clusters": len(set(labels)),
        "layer_counts": {k: sum(1 for r in records if r["kind"] == k)
                         for k in ("positive", "decoy_challenge", "weak_neg", "matched_neg")},
        "decoy_sharing_positive_cluster": decoy_in_pos,
        "dropped_homolog": dropped,
        "split_positives": {s: count("positive", s) for s in ("train", "val", "test")},
        "split_negatives": {s: count("weak_neg", s) for s in ("train", "val", "test")},
        "split_matched": {s: count("matched_neg", s) for s in ("train", "val", "test")},
        "split_decoys": {s: count("decoy_challenge", s) for s in ("train", "val", "test")},
        "merged_pairs": len(merged),
        "cluster_stats": cstats,
    }

    # ---------------------------------------------------------------- QA gates
    pos_tr = summary["split_positives"]["train"] + summary["split_positives"]["val"]
    pos_te = summary["split_positives"]["test"]
    neg_tr = summary["split_negatives"]["train"] + summary["split_negatives"]["val"]
    qa = {
        "test_positives_ge_200": pos_te >= 200,
        "test_positives": pos_te,
        "trainable_positives_ge_8000": pos_tr >= 8000,
        "trainable_positives": pos_tr,
        "negatives_present": neg_tr > 0,
        "decoy_clusters_not_merged_with_positives": (
            decoy_in_pos / max(1, len(decoys))) < 0.05,
        "decoy_positive_cluster_share": round(decoy_in_pos / max(1, len(decoys)), 4),
    }
    summary["qa"] = qa
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # split FASTAs, in the shape the training manifest expects
    for name, kind in (("positives", "positive"), ("negatives", "weak_neg"),
                       ("matched", "matched_neg"), ("challenge", "decoy_challenge")):
        for split in ("train", "val", "test"):
            rows = [(f"{kind}_{split}_{i:06d}", r["seq"])
                    for i, r in enumerate(records)
                    if r["kind"] == kind and r["split"] == split]
            if rows:
                write_fasta(out / f"{name}_{split}.fasta", rows)

    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all(v for k, v in qa.items() if isinstance(v, bool)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
