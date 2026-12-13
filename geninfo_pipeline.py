"""
geninfo_pipeline: reusable steps for estimating the genetic information for
discrimination (Lambda) from a case-control sample inside a trusted research
environment (TRE).

Everything printed or written by these functions is aggregate and
SDC-safe: counts below 10 are shown as "<10", no minima or maxima of
individual-level variables are reported, and no individual-level rows are
written except the case-control keep/status files produced by
select_case_control (which stay inside the TRE).

Command-line use (designed to be embedded in a short job command):

  python3 -m geninfo_pipeline select --pheno t1d_pheno.tsv --status-col t1d \
      --case 2 --control 1 --keep ancestry_eur_fid.tsv --psam chr22.psam \
      --ratio 1 --seed 20261213 --out t1d_cc

  python3 -m geninfo_pipeline run --grm t1d_cc --y t1d_cc_y.tsv --label primary \
      --thr 0.03 --df 1 --king t1d_cc.kin0 ofh_kinship.txt --out geninfo_t1d_primary

Python use: select_case_control(...), run_geninfo(...).
"""
from __future__ import annotations

import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

__all__ = ["cnt", "SDCLog", "select_case_control", "load_grm_status",
           "summarize_blocks", "king_crosscheck", "run_geninfo", "main"]


# ── SDC helpers ──────────────────────────────────────────────────────────────

def cnt(n) -> str:
    """Count as a string, with values below 10 shown as '<10'."""
    n = int(n)
    return "<10" if n < 10 else str(n)


class SDCLog:
    """Print aggregate messages and keep them for a summary file."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.lines.append(msg)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def _read_table(path: str, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", dtype=str, **kw)
    df.columns = [c.lstrip("#") for c in df.columns]
    return df


# ── step 1: case-control sample ──────────────────────────────────────────────

def select_case_control(pheno: str, status_col: str, case_value: str,
                        control_value: str, *, keep: tuple = (), psam: str | None = None,
                        ratio: float = 1.0, seed: int = 20261213,
                        out: str = "cc", log=print) -> pd.DataFrame:
    """
    Select all cases and a simple random sample of round(ratio * n_cases)
    controls.

    pheno       : whitespace-delimited file with an IID column and status_col
    keep        : files with an IID column; only IIDs present in all are used
                  (e.g. an ancestry list)
    psam        : plink2 .psam of the genotype data; restricts to genotyped IIDs
                  and supplies FID
    Writes <out>_keep.tsv (#FID IID, a plink2 --keep file) and <out>_y.tsv
    (IID y, y = 1 case / 0 control).  Logs counts only.
    """
    ph = _read_table(pheno).drop_duplicates("IID")
    log(f"phenotype rows: {cnt(len(ph))}")
    for k in keep:
        ids = set(_read_table(k)["IID"])
        ph = ph[ph["IID"].isin(ids)]
        log(f"after keep {os.path.basename(k)}: {cnt(len(ph))}")
    fid = None
    if psam is not None:
        ps = _read_table(psam)
        ph = ph[ph["IID"].isin(set(ps["IID"]))]
        log(f"after restricting to genotyped: {cnt(len(ph))}")
        if "FID" in ps.columns:
            fid = ps.set_index("IID")["FID"]
    try:                                        # numeric codes: 2 matches "2.0"
        st, cv, kv = pd.to_numeric(ph[status_col], errors="coerce"), float(case_value), float(control_value)
    except ValueError:
        st, cv, kv = ph[status_col], str(case_value), str(control_value)
    is_case = (st == cv).to_numpy()
    cases = ph[is_case]
    pool = ph[(st == kv).to_numpy()]
    n_ctrl = int(round(ratio * len(cases)))
    log(f"cases {cnt(len(cases))}; controls available {cnt(len(pool))}; "
        f"other/missing status {cnt(len(ph) - len(cases) - len(pool))}")
    if n_ctrl > len(pool):
        raise ValueError("not enough controls for the requested ratio")
    rng = np.random.default_rng(seed)
    ctrl = pool.iloc[np.sort(rng.choice(len(pool), size=n_ctrl, replace=False))]
    cc = pd.concat([cases.assign(y=1), ctrl.assign(y=0)])
    if fid is not None:
        cc["#FID"] = cc["IID"].map(fid)
    elif "FID" in cc.columns:
        cc["#FID"] = cc["FID"]
    else:
        cc["#FID"] = cc["IID"]
    if not (cc["IID"].is_unique and cc["#FID"].notna().all()):
        raise ValueError("duplicate IIDs or missing FIDs in the selected sample")
    cc[["#FID", "IID"]].to_csv(f"{out}_keep.tsv", sep="\t", index=False)
    cc[["IID", "y"]].to_csv(f"{out}_y.tsv", sep="\t", index=False)
    log(f"sample: {cnt(cc.y.sum())} cases + {cnt((cc.y == 0).sum())} controls "
        f"(ratio {ratio}, seed {seed}); wrote {out}_keep.tsv, {out}_y.tsv")
    return cc[["IID", "y"]]


# ── step 4: blocks, KING check, posterior ────────────────────────────────────

def load_grm_status(grm_prefix: str, y_file: str):
    """Read a plink2 square-bin GRM and align case-control status to it."""
    from grm_functions import read_plink2_rel_bin
    A, iids = read_plink2_rel_bin(grm_prefix)
    ydf = _read_table(y_file)
    ymap = dict(zip(ydf["IID"], ydf["y"].astype(int)))
    missing = sum(i not in ymap for i in iids)
    if missing:
        raise ValueError(f"{cnt(missing)} GRM IDs have no status in {y_file}")
    y = np.array([ymap[i] for i in iids], dtype=float)
    return A, y, list(iids)


def summarize_blocks(blocks: dict, log=print) -> dict:
    """Log the block-size table and within-block pair counts by status."""
    bi, gb, yp = blocks["block_info"], blocks["gb"], blocks["y_perm"]
    sizes = bi["sizes_summary"]
    log(f"n_blocks = {cnt(bi['n_blocks'])}; Cholesky methods: "
        f"{ {k: cnt(v) for k, v in blocks['chol_methods'].items()} }")
    log("block size : number of blocks (number of cases in blocks of this size)")
    for s in sorted(sizes):
        log(f"  {s:4d} : {cnt(sizes[s])} ({cnt(yp[gb.idx_by_size[s]].sum())})")
    n_rel = sum(s * n for s, n in sizes.items() if s >= 2)
    largest = max(sizes)
    log(f"individuals in blocks of size >= 2: {cnt(n_rel)}; largest block size: "
        f"{largest if sizes[largest] >= 10 else 'suppressed (<10 blocks)'}")
    pairs = {"case-case": 0, "case-control": 0, "control-control": 0}
    for s in gb.sizes:
        if s < 2:
            continue
        k = yp[gb.idx_by_size[s]].reshape(-1, s).sum(1)
        pairs["case-case"] += int((k * (k - 1) / 2).sum())
        pairs["control-control"] += int(((s - k) * (s - k - 1) / 2).sum())
        pairs["case-control"] += int((k * (s - k)).sum())
    log("within-block pairs by status: " + ", ".join(f"{k} {cnt(v)}" for k, v in pairs.items()))
    return {"n_related": n_rel, "pairs": pairs}


_KING_COLS = [("IID1", "IID2", "KINSHIP"), ("ID1", "ID2", "Kinship")]


def king_crosscheck(path: str, A, iids, labels, *, min_kinship: float = 0.0442,
                    log=print) -> dict | None:
    """
    Compare blocks with a KING table (plink2 .kin0 or the KING ID1/ID2/Kinship
    format): fraction of pairs with kinship > min_kinship that fall in the
    same block, and correlation of 2*kinship with the standardised GRM entry.
    """
    name = os.path.basename(path)
    if not os.path.exists(path):
        log(f"KING check ({name}): file not present")
        return None
    head = _read_table(path, nrows=0).columns
    cols = next((c for c in _KING_COLS if set(c) <= set(head)), None)
    if cols is None:
        log(f"KING check ({name}): unrecognised columns")
        return None
    id1, id2, kcol = cols
    pos = {iid: i for i, iid in enumerate(iids)}
    k = _read_table(path, usecols=lambda c: c.lstrip("#") in cols)
    k = k[k[id1].isin(pos) & k[id2].isin(pos)]
    kin = pd.to_numeric(k[kcol], errors="coerce").to_numpy()
    sel = kin > min_kinship
    i = np.array([pos[v] for v in k[id1]], dtype=int)[sel]
    j = np.array([pos[v] for v in k[id2]], dtype=int)[sel]
    kin = kin[sel]
    if len(i) < 10:
        log(f"KING check ({name}): <10 pairs with kinship > {min_kinship} in the sample")
        return None
    sd = np.sqrt(np.asarray(np.diagonal(A)))
    grm = np.array([A[a, b] for a, b in zip(i, j)]) / sd[i] / sd[j]
    same = float(np.mean(labels[i] == labels[j]))
    r = float(np.corrcoef(2 * kin, grm)[0, 1])
    d = float(np.mean(grm - 2 * kin))
    log(f"KING check ({name}): {cnt(len(i))} pairs with kinship > {min_kinship}; "
        f"{same:.3f} in the same block; corr(2*kinship, GRM) = {r:.3f}; "
        f"mean GRM - 2*kinship = {d:+.3f}")
    return {"n_pairs": len(i), "same_block": same, "corr": r, "mean_diff": d}


def run_geninfo(grm_prefix: str, y_file: str, label: str, *,
                corr_threshold: float = 0.03, mu_prior_df: float = 1.0,
                n_chains: int = 8, n_warmup: int = 2000, n_samples: int = 10000,
                seed: int = 20261213, king: tuple = (), out: str | None = None,
                title: str | None = None) -> dict:
    """
    Full step: read GRM and status, build blocks of relatives, KING
    cross-check, PG-Gibbs posterior of mu = Lambda, plots.

    Writes <out>_summary.txt (aggregate log), <out>_mu.npz (posterior draws of
    the global parameters only) and <out>_{posterior,trace,pairs}.png.
    """
    import matplotlib
    matplotlib.use("Agg")
    from geneticinfo import (build_blocks_from_grm, sample_posterior,
                             summarize_and_plot, plot_trace, plot_pairs)
    out = out or f"geninfo_{label}"
    log = SDCLog()
    log(f"run {label}: corr_threshold={corr_threshold}, mu_prior_df={mu_prior_df}, "
        f"chains={n_chains}, warmup={n_warmup}, samples={n_samples}, seed={seed}")
    A, y, iids = load_grm_status(grm_prefix, y_file)
    log(f"M = {cnt(len(y))}: {cnt(y.sum())} cases, {cnt(len(y) - y.sum())} controls")

    t0 = time.time()
    blocks = build_blocks_from_grm(A, y, corr_threshold=corr_threshold, verbose=False)
    log(f"blocks built in {time.time() - t0:.0f} s")
    summarize_blocks(blocks, log=log)
    for path in king:
        king_crosscheck(path, A, iids, blocks["labels"], log=log)

    t0 = time.time()
    result = sample_posterior(None, None, blocks=blocks, n_chains=n_chains,
                              n_warmup=n_warmup, n_samples=n_samples, n_blas_threads=1,
                              mu_prior_df=mu_prior_df, progress_bar=False, seed=seed)
    log(f"sampling wall time {time.time() - t0:.0f} s")
    stats = summarize_and_plot(result, title=title or label, outfile=f"{out}_posterior.png")
    plot_trace(result, outfile=f"{out}_trace.png", title=label)
    plot_pairs(result, outfile=f"{out}_pairs.png", title=label)
    log("posterior summary for mu = Lambda (nats): " + ", ".join(
        f"{k} = {v:.4g}" if isinstance(v, (float, np.floating)) else f"{k} = {v}"
        for k, v in stats.items()))
    mu = result["mu_all"]
    log(f"Lambda posterior mean {mu.mean():.3f}, median {np.median(mu):.3f}, "
        f"95% interval {np.quantile(mu, 0.025):.3f} - {np.quantile(mu, 0.975):.3f}; "
        f"exp(Lambda) (approx. lambda_S) median {np.exp(np.median(mu)):.2f}")
    glob = {k: np.stack([c[k] for c in result["chain_dicts"]])
            for k in ("mu", "p", "ll") if k in result["chain_dicts"][0]}
    np.savez(f"{out}_mu.npz", **glob)
    log.save(f"{out}_summary.txt")
    return stats


# ── command line ─────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="geninfo_pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select", help="case-control sample")
    s.add_argument("--pheno", required=True)
    s.add_argument("--status-col", required=True)
    s.add_argument("--case", required=True)
    s.add_argument("--control", required=True)
    s.add_argument("--keep", nargs="*", default=[])
    s.add_argument("--psam")
    s.add_argument("--ratio", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=20261213)
    s.add_argument("--out", default="cc")

    r = sub.add_parser("run", help="blocks + posterior of Lambda")
    r.add_argument("--grm", required=True, help="plink2 .rel.bin/.rel.id prefix")
    r.add_argument("--y", required=True, help="IID y file")
    r.add_argument("--label", required=True)
    r.add_argument("--thr", type=float, default=0.03)
    r.add_argument("--df", type=float, default=1.0)
    r.add_argument("--chains", type=int, default=8)
    r.add_argument("--warmup", type=int, default=2000)
    r.add_argument("--samples", type=int, default=10000)
    r.add_argument("--seed", type=int, default=20261213)
    r.add_argument("--king", nargs="*", default=[])
    r.add_argument("--out")
    r.add_argument("--title")

    a = ap.parse_args(argv)
    if a.cmd == "select":
        select_case_control(a.pheno, a.status_col, a.case, a.control, keep=tuple(a.keep),
                            psam=a.psam, ratio=a.ratio, seed=a.seed, out=a.out)
    else:
        run_geninfo(a.grm, a.y, a.label, corr_threshold=a.thr, mu_prior_df=a.df,
                    n_chains=a.chains, n_warmup=a.warmup, n_samples=a.samples,
                    seed=a.seed, king=tuple(a.king), out=a.out, title=a.title)


if __name__ == "__main__":
    main()
