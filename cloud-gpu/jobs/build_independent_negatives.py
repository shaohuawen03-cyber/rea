#!/usr/bin/env python3
"""An independent negative pool for gate C, drawn from species the training pool excluded.

The problem this solves
-----------------------
Gate C needs negatives the model has never seen. The training negatives came from
UniProt bacteria/cytoplasm fragments (11,172 proteins, 1,752 organisms). Reusing that
pool - or a subset of it - and calling the result "external" would be circular: the
fragments overlap, the species overlap, and the model has already been fitted on that
distribution.

How independence is established here
------------------------------------
1. **Species disjoint.** The species list of the training pool's TSV is read and every
   protein from those organisms is refused. Proteins are in the pool because of the
   query that produced them, so the disjoint set is a genuinely different sample of
   bacterial cytoplasm.
2. **Fragment disjoint.** Training used 3 random fragments per protein, positions chosen
   from a fixed seed. This module uses a *different* seed and disjoint proteins, so a
   literal fragment collision is impossible; the assertion below checks it anyway.
3. **Amino-acid 4-mer similarity to the positives is refused** at the same 0.8 threshold
   the training pool used, so a fragment that looks like an AMP cannot enter.
4. **Composition-matched at build time**, to the positive mean composition, so the gate C
   AUROC is not inflated by an easy negative distribution. This is the stricter choice and
   it is the number the gate is judged on.

What this is NOT
----------------
Still fragments of bacterial cytoplasmic proteins - a "weak" negative by the standard of
experimentally verified inactivity. No such public source is reachable here. The report says
so; the point of this module is to remove the *overlap*, not to upgrade the label quality.

    python cloud-gpu/jobs/build_independent_negatives.py \
        --uniprot-fasta uniprot_bacteria_cytoplasm_reviewed.fasta.gz \
        --uniprot-tsv  uniprot_bacteria_cytoplasm_reviewed.tsv.gz \
        --positives cloud-gpu/results/.../v6_test_positives_test.fasta \
        --train-negatives cloud-gpu/results/.../v6_test_negatives_test.fasta \
        --out /kaggle/working/gate_c_negatives.fasta --n 6000
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from pathlib import Path

AA = set("ACDEFGHIKLMNPQRSTVWY")
# Same keyword screen the training pool used - an antimicrobial-adjacent protein is not a
# negative, whatever organism it came from.
EXCLUDE_RE = re.compile(
    r"antimicrobial|bacteriocin|defensin|antibiotic|microcin|lantibio|nisin|pediocin|"
    r"thuricin|cytolysin|subtilin|enterocin|leucocin", re.I)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    op = gzip.open if str(path).endswith(".gz") else open
    out, cur = [], None
    with op(path, "rt", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    out.append(cur)
                cur = [line[1:], ""]
            elif cur:
                cur[1] += line
    if cur:
        out.append(cur)
    return [(h, s.upper()) for h, s in out]


def load_species(tsv_gz: Path) -> set[str]:
    with gzip.open(tsv_gz, "rt", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        i_org = header.index("Organism") if "Organism" in header else None
        if i_org is None:
            raise SystemExit(f"no Organism column in {header[:8]}")
        return {p[i_org] for p in
                (line.rstrip("\n").split("\t") for line in f)
                if len(p) > i_org}


def aac(seq: str) -> list[float]:
    n = max(1, len(seq))
    return [seq.count(a) / n for a in "ACDEFGHIKLMNPQRSTVWY"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uniprot-fasta", required=True)
    ap.add_argument("--uniprot-tsv", required=True)
    ap.add_argument("--positives", required=True)
    ap.add_argument("--train-negatives", required=True,
                    help="the pool the training run used; used only for the disjointness assertion")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=4242,
                    help="deliberately different from the training pool's 11")
    ap.add_argument("--max-per-protein", type=int, default=2)
    ap.add_argument("--report", default="")
    a = ap.parse_args()

    pos = [s for _, s in read_fasta(Path(a.positives)) if 5 <= len(s) <= 50]
    train_neg = {s for _, s in read_fasta(Path(a.train_negatives))}
    species = load_species(Path(a.uniprot_tsv))
    pos_kmers = {s[i:i + 4] for s in pos for i in range(len(s) - 3)}

    pbar = [0.0] * 20
    for s in pos:
        c = aac(s)
        for i in range(20):
            pbar[i] += c[i]
    pbar = [x / max(1, len(pos)) for x in pbar]

    rng = random.Random(a.seed)
    stats = {"proteins_total": 0, "species_excluded": 0, "keyword_excluded": 0,
             "fragments_raw": 0, "nonstandard": 0, "amp_like": 0, "collides_train_neg": 0,
             "eligible": 0, "kept": 0, "seed": a.seed,
             "distinct_species_used": set()}
    cands: list[tuple[float, str, str, str]] = []

    for header, seq in read_fasta(Path(a.uniprot_fasta)):
        stats["proteins_total"] += 1
        acc = header.split("|")[1] if "|" in header else header.split()[0]
        if EXCLUDE_RE.search(header):
            stats["keyword_excluded"] += 1
            continue
        org = ""
        for tag in ("OS=", "ORGANISM="):
            i = header.find(tag)
            if i >= 0:
                org = header[i + len(tag):].split(" OX=")[0].strip()
                break
        # Species-level exclusion. The organism string in the FASTA header and in the TSV
        # are both taken from the same UniProt release, so a match means the training pool
        # drew from this organism.
        if org and org in species:
            stats["species_excluded"] += 1
            continue
        L = len(seq)
        if L < 100:
            continue
        picked = 0
        for _ in range(a.max_per_protein * 2):
            if picked >= a.max_per_protein:
                break
            flen = rng.randint(8, 50)
            if flen > L:
                continue
            start = rng.randint(0, L - flen)
            frag = seq[start:start + flen]
            stats["fragments_raw"] += 1
            if any(c not in AA for c in frag):
                stats["nonstandard"] += 1
                continue
            kmers = [frag[i:i + 4] for i in range(len(frag) - 3)]
            if kmers and sum(1 for k in kmers if k in pos_kmers) / len(kmers) > 0.8:
                stats["amp_like"] += 1
                continue
            if frag in train_neg:
                stats["collides_train_neg"] += 1
                continue
            picked += 1
            c = aac(frag)
            d = sum((c[i] - pbar[i]) ** 2 for i in range(20))
            cands.append((d, frag, acc, org))

    stats["eligible"] = len(cands)
    # Composition-matched: keep the closest-to-positive-composition half. Stricter
    # negatives make the gate C number lower, and a lower number that survives scrutiny is
    # worth more than a higher one that does not.
    cands.sort(key=lambda x: x[0])
    cut = len(cands) // 2
    chosen: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for d, frag, acc, org in cands[:cut]:
        if frag in seen:
            continue
        seen.add(frag)
        chosen.append((frag, acc, org))
        if org:
            stats["distinct_species_used"].add(org)
        if len(chosen) >= a.n:
            break

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, (frag, acc, org) in enumerate(chosen):
            f.write(f">gc{i:05d}|{acc}\n{frag}\n")
    stats["kept"] = len(chosen)
    stats["distinct_species_used"] = len(stats["distinct_species_used"])
    stats["train_pool_species"] = len(species)
    stats["positives_n"] = len(pos)
    stats["overlap_with_train_negatives"] = len({c[0] for c in chosen} & train_neg)
    stats["out_bytes"] = out.stat().st_size
    stats["note"] = ("species-disjoint from the training negative pool; composition-matched; "
                     "still weak (non-activity) labels - not experimentally verified inactives")
    if stats["overlap_with_train_negatives"]:
        raise SystemExit(f"overlap {stats['overlap_with_train_negatives']} - not independent")
    rep = Path(a.report) if a.report else out.with_suffix(".summary.json")
    rep.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
