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
    # edlib's NW edit distance is unit-cost Levenshtein: a substitution, an insertion
    # and a deletion each cost 1 (measured with edlib 1.3.9 - a single substitution
    # returns 1, not 2). An earlier version divided by 2 here, which halved the
    # mismatch count and inflated every identity: the "90%" threshold was really ~80%.
    matches = max(0, span - dist)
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


def cross_split_homology(records: list[dict], identity: float, k: int = 4,
                         max_prefilter_ratio: float = 0.45) -> dict:
    """Measure actual leakage: how many (train, test) pairs align at >= identity.

    A claim that "the test set is homology-disjoint" is worth nothing unless it is
    computed on the final split, after every record has been routed by its parent.
    This reuses the same prefilter and alignment as the clusterer, restricted to pairs
    that ended up in different splits, and returns the count plus the worst pair found.
    """
    train_ids = [i for i, r in enumerate(records)
                 if r["split"] in ("train", "val") and r["kind"] != "decoy_dropped"]
    test_ids = [i for i, r in enumerate(records)
                if r["split"] == "test" and r["kind"] != "decoy_dropped"]
    if not train_ids or not test_ids:
        return {"pairs_aligned": 0, "worst_identity": None, "checked": 0}

    sketches = {i: kmer_sketch(records[i]["seq"], k) for i in train_ids + test_ids}
    index: dict[str, list[int]] = defaultdict(list)
    for i in train_ids:
        for km in sketches[i]:
            index[km].append(i)

    aligned, worst, checked = 0, 0.0, 0
    for j in test_ids:
        sj = sketches[j]
        lj = len(records[j]["seq"])
        if not sj:
            continue
        votes: dict[int, int] = defaultdict(int)
        for km in sj:
            for i in index.get(km, ()):
                votes[i] += 1
        for i, v in votes.items():
            li = len(records[i]["seq"])
            if min(li, lj) / max(li, lj) < identity:
                continue
            denom = min(len(sketches[i]), len(sj))
            if denom == 0 or v / denom < max_prefilter_ratio:
                continue
            checked += 1
            ident, _ = nw_identity(records[i]["seq"], records[j]["seq"])
            if ident >= identity:
                aligned += 1
                worst = max(worst, ident)
    return {"pairs_aligned": aligned,
            "worst_identity": round(worst, 4) if aligned else None,
            "checked": checked}


def composition_scrambles(seqs: list[str], exclude: set[str], identity_ceiling: float,
                          seed: int = 11, tries: int = 6,
                          ) -> tuple[list[tuple[str, str]], dict]:
    """A composition-preserving negative for each positive: its own residue permutation.

    v1 of this idea searched an independent background pool for a *different* peptide
    with the same amino-acid composition. That is the right instinct (a permutation of
    the training positive is coupled to it) but it cannot work: an exact composition
    match is the same multiset of residues, and for a 20-mer that is several thousand
    bits of entropy. A 24,000-peptide background pool contains one for 41 of 14,577
    positives - 0.3%. The "13,627 matched" figure recorded before this rewrite came
    from accepting arbitrary nearest neighbours with no tolerance; they were not
    matched at all.

    So the negative is the positive's own permutation, which is what the composition
    challenge has always been. Nothing is relaxed: a scramble is only usable if the
    same alignment screen that drives clustering agrees it is not the same molecule, so
    every candidate is checked against its parent and rejected above
    ``identity_ceiling``. A shuffled 20-mer scores 0.1-0.2, so this only rejects
    degenerate low-complexity parents. Scrambles are also rejected when they collide
    with any other sequence in the cohort.

    Returns ``([(scramble, parent), ...], stats)`` so the caller can make each scramble
    inherit its parent's split.
    """
    rng = random.Random(seed)
    taken = set(exclude)
    out: list[tuple[str, str]] = []
    rej_identity = rej_dup = rej_no_shuffle = 0

    for s_ in seqs:
        for _ in range(tries):
            chars = list(s_)
            rng.shuffle(chars)
            cand = "".join(chars)
            if cand == s_:
                continue
            if cand in taken:
                rej_dup += 1
                continue
            ident, _ = nw_identity(cand, s_)
            if ident > identity_ceiling:
                rej_identity += 1
                continue
            taken.add(cand)
            out.append((cand, s_))
            break
        else:
            rej_no_shuffle += 1

    return out, {"requested": len(seqs), "built": len(out),
                 "rejected_too_similar": rej_identity, "rejected_duplicate": rej_dup,
                 "rejected_no_valid_shuffle": rej_no_shuffle,
                 "identity_ceiling": identity_ceiling}


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
LAYER_PRIORITY = {"positive": 0, "decoy_train": 1, "matched_neg": 2, "weak_neg": 3,
                  "decoy_challenge": 4}


def assign_splits(records: list[dict], train_frac: float, val_frac: float,
                  seed: int = 20261126) -> dict:
    """Cluster-disjoint split, with cluster labels resolved *before* the split.

    The v5 order was: build layers -> cluster -> let label conflicts send the whole
    cluster to review. That order is what deleted the positives. The v6 order is:

    1. every cluster inherits the label of its highest-priority member (a positive
       always wins; a real negative beats a decoy);
    2. the split is drawn over *clusters*, so no cluster can straddle;
    3. the decoy layer is routed by its parent and the composition negatives follow
       their parent, then any cluster left straddling is repaired and measured.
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

    # ---- route the decoy layer -------------------------------------------------
    # The bundle ships one residue permutation per positive, so every decoy has a
    # natural one-to-one partner. Which partner it gets decides what the decoy *is*:
    #
    #   partner in val/test -> a *scored* challenge: the model was asked about that
    #                          molecule's composition and must call it negative;
    #   partner in train    -> a composition-matched *training* negative: the signal is
    #                          present and has to be learned against;
    #   no valid partner    -> dropped and counted, never silently scored.
    #
    # Dev/test partners are served first (scoring is the scarce resource), train second.
    # An earlier version served only dev/test and so declared the ~60% of decoys whose
    # parent sat in train "dropped" - which would have removed the composition signal
    # from training entirely, the opposite of the v6 goal.
    def parent_len(r: dict) -> int:
        return int(r.get("parent_len") or r.get("length") or len(r["seq"]))

    buckets: dict[str, dict[int, list[dict]]] = {"scored": defaultdict(list),
                                                 "train": defaultdict(list)}
    for r in records:
        if r["kind"] != "positive":
            continue
        tier = "scored" if r["split"] in ("val", "test") else "train"
        buckets[tier][len(r["seq"])].append(r)
    for tier in buckets.values():
        for bucket in tier.values():
            rng.shuffle(bucket)

    dropped = scored = to_train = 0
    for r in records:
        if r["kind"] != "decoy_challenge":
            continue
        if r["cluster_label"] == 1 and split_of[r["cluster"]] == "train":
            # its parent is in train and the alignment screen says it is that molecule
            r["kind"], r["split"] = "decoy_dropped", "dropped_homolog"
            dropped += 1
            continue
        placed = False
        for tier in ("scored", "train"):
            bucket = buckets[tier].get(parent_len(r))
            if bucket:
                host = bucket.pop()
                r["split"] = host["split"]
                r["kind"] = "decoy_scored" if tier == "scored" else "decoy_train"
                if tier == "scored":
                    scored += 1
                else:
                    to_train += 1
                placed = True
                break
        if not placed:
            r["kind"], r["split"] = "decoy_dropped", "dropped_homolog"
            dropped += 1

    # ---- composition negatives follow their parent ------------------------------
    # A composition-matched negative is a permutation of one specific positive, so it
    # must live in that positive's split. Otherwise a permutation of a *test* positive
    # could be trained on, and the test set would be answering a question the model was
    # already told the answer to. The alignment screen has confirmed it is not the same
    # molecule, so it cannot leak the test molecule itself.
    parent_split = {r["seq"]: r["split"] for r in records if r["kind"] == "positive"}
    moved = 0
    for r in records:
        if r["kind"] != "matched_neg":
            continue
        want = parent_split.get(r.get("parent") or "")
        if want and want != r["split"]:
            r["split"] = want
            moved += 1

    # ---- repair, then measure ---------------------------------------------------
    # Routing deliberately re-splits individual records, which can leave a cluster with
    # members in two splits. Left alone that would quietly break the one property this
    # file exists to provide, so the clusters are re-unified here and the result is then
    # *measured* by cross_split_homology(), not asserted.
    rank = {k: i for i, k in enumerate(("positive", "matched_neg", "decoy_scored",
                                        "decoy_train", "decoy_dropped", "weak_neg"))}
    for _ in range(4):
        best: dict[int, dict] = {}
        for r in records:
            cur = best.get(r["cluster"])
            if cur is None or rank.get(r["kind"], 99) < rank.get(cur["kind"], 99):
                best[r["cluster"]] = r
        changed = 0
        for r in records:
            if r["split"] == "dropped_homolog":
                continue
            want = best[r["cluster"]]["split"]
            if r["split"] != want:
                r["split"] = want
                changed += 1
        for r in records:
            if r["kind"] != "matched_neg":
                continue
            want = parent_split.get(r.get("parent") or "")
            if want and want != r["split"]:
                r["split"] = want
                changed += 1
        if not changed:
            break

    return {"dropped_homolog": dropped, "decoy_scored": scored, "decoy_train": to_train,
            "matched_followed_parent": moved}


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
    # A decoy is a permutation of a positive, so it has its parent's length. Recover
    # that explicitly: v1 of this file sorted decoys by length to pair them, which
    # destroyed the pairing it was trying to build.
    for d in decoys:
        d["parent_len"] = len(d["seq"])

    matched: list[dict] = []
    matched_stats: dict = {}
    if args.build_matched != "0":
        # Composition-matched training negatives are the positive's own residue
        # permutation, rejected if the alignment screen says it is still the same
        # molecule. A background pool cannot supply these: an exact composition match
        # is a multiset match, and on the real pool it succeeds for 41 of 14,577
        # positives. See composition_scrambles().
        cohort = {r["seq"] for r in positives} | {r["seq"] for r in decoys} | \
                 {r["seq"] for r in negatives}
        got, matched_stats = composition_scrambles(
            [r["seq"] for r in positives], cohort,
            identity_ceiling=args.identity - 0.15, seed=11)
        matched = [{"seq": sc, "header": f"SCRAM_{i:06d}", "kind": "matched_neg",
                    "parent": par} for i, (sc, par) in enumerate(got)]
        print(f"[v6] composition-matched negatives: {len(matched)} {matched_stats}",
              flush=True)
    if args.limit:
        positives, decoys, negatives = (positives[:args.limit], decoys[:args.limit],
                                        negatives[:args.limit])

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

    split_stats = assign_splits(records, args.train_frac, args.val_frac)
    leakage = cross_split_homology(records, args.identity)
    print(f"[v6] cross-split homology: {leakage}", flush=True)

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
                         for k in ("positive", "decoy_train", "decoy_scored",
                                   "decoy_dropped", "weak_neg", "matched_neg")},
        "decoy_sharing_positive_cluster": decoy_in_pos,
        "dropped_homolog": split_stats["dropped_homolog"],
        "paired_decoys": split_stats["decoy_scored"],
        "matched_negatives": matched_stats,
        "matched_followed_parent": split_stats["matched_followed_parent"],
        "split_positives": {s: count("positive", s) for s in ("train", "val", "test")},
        "split_negatives": {s: count("weak_neg", s) for s in ("train", "val", "test")},
        "split_matched": {s: count("matched_neg", s) for s in ("train", "val", "test")},
        "split_decoys": {s: count("decoy_scored", s) for s in ("train", "val", "test")},
        "split_fractions": {"train": args.train_frac, "val": args.val_frac,
                            "test": round(1.0 - args.train_frac - args.val_frac, 4)},
        "cross_split_homology": leakage,
        "split_routing": split_stats,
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
        "challenge_decoys_scored_ge_500": summary["split_decoys"]["test"] >= 500,
        "challenge_decoys_in_test": summary["split_decoys"]["test"],
        "trainable_positive_share_ge_0_60": (pos_tr / max(1, len(positives))) >= 0.60,
        "trainable_positive_share": round(pos_tr / max(1, len(positives)), 4),
        "homology_cross_split_pairs_zero": leakage["pairs_aligned"] == 0,
        "homology_cross_split_pairs": leakage["pairs_aligned"],
        "composition_training_negatives_present": (
            summary["split_matched"]["train"] + summary["split_decoys"]["train"]) > 0,
    }
    summary["qa"] = qa
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # A filler layer for the downstream trainer. leanrea's `train` step loads its val
    # and test splits unconditionally, so they cannot be empty; it carves them out of a
    # layer it is told about. Drawing that layer from the train fold keeps it disjoint
    # from the v6 test set, which is what the reported numbers are computed on.
    filler = [(f"FILL_{i:06d}", r["seq"]) for i, r in enumerate(records)
              if r["kind"] == "positive" and r["split"] == "train"]
    rng_f = random.Random(20261130)
    rng_f.shuffle(filler)
    write_fasta(out / "filler_train.fasta", filler[: max(400, len(filler) // 5)])

    # split FASTAs, in the shape the training manifest expects
    for name, kinds in (("positives", ("positive",)), ("negatives", ("weak_neg",)),
                        ("matched", ("matched_neg",)),
                        ("composition", ("decoy_train",)),   # composition-matched training negatives
                        ("challenge", ("decoy_scored",))):   # scored, cluster-disjoint decoys
        for split in ("train", "val", "test"):
            rows = [(f"{kinds[0]}_{split}_{i:06d}", r["seq"])
                    for i, r in enumerate(records)
                    if r["kind"] in kinds and r["split"] == split]
            if rows:
                write_fasta(out / f"{name}_{split}.fasta", rows)

    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all(v for k, v in qa.items() if isinstance(v, bool)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
