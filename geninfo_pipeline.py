"""
geninfo_pipeline: reusable steps for estimating the genetic information for
discrimination (Lambda) from a case-control sample inside a trusted research
environment (TRE).

Everything printed by these functions is aggregate and SDC-safe: counts
below 10 are shown as "<10" and no minima or maxima of individual-level
variables are reported.  Files: the keep/status files (select) and the
blocks file (blocks) are individual-level and stay inside the TRE; the
samples file (sample) and the summary/plots (summarize) are aggregate.

Command-line use (designed to be embedded in short job commands):

  python3 -m geninfo_pipeline select --pheno t1d_pheno.tsv --status-col t1d \
      --case 2 --control 1 --keep ancestry_eur_fid.tsv --psam chr22.psam \
      --ratio 1 --seed 20261213 --out t1d_cc
  python3 -m geninfo_pipeline blocks --grm t1d_cc --y t1d_cc_y.tsv --thr 0.03 \
      --king t1d_cc.kin0 ofh_kinship.txt --out t1d_cc_thr03
  python3 -m geninfo_pipeline sample --blocks t1d_cc_thr03_blocks.npz \
      --out t1d_primary --n-chains 8 --n-warmup 2000 --n-samples 10000 \
      --mu-prior-df 1 --seed 20261213          # every sample_posterior setting is an option
  python3 -m geninfo_pipeline summarize --samples t1d_primary_samples.npz --out t1d_primary

Python use: select_case_control, make_blocks, run_sampler, summarize_samples.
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
           "summarize_blocks", "sdc_block_info", "king_crosscheck", "make_blocks",
           "run_sampler", "summarize_samples", "main"]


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


def sdc_block_info(block_info: dict) -> dict:
    """Copy of block_info with counts thresholded (for logs and exported files)."""
    return {"M": cnt(block_info["M"]), "n_blocks": cnt(block_info["n_blocks"]),
            "corr_threshold": block_info.get("corr_threshold"),
            "sizes_summary": {int(s): cnt(n) for s, n in block_info["sizes_summary"].items()}}


def make_blocks(grm_prefix: str, y_file: str, *, corr_threshold: float = 0.03,
                max_block_size: int | None = None, king: tuple = (),
                out: str = "blocks") -> dict:
    """
    Build blocks of relatives from a plink2 GRM and save them.

    Writes <out>_blocks.npz (individual-level: keep inside the TRE) and
    <out>_blocks_summary.txt (aggregate: block sizes, pair counts by status,
    KING cross-check).
    """
    from geneticinfo import build_blocks_from_grm, save_blocks
    log = SDCLog()
    log(f"blocks: grm={grm_prefix}, y={y_file}, corr_threshold={corr_threshold}, "
        f"max_block_size={max_block_size}")
    A, y, iids = load_grm_status(grm_prefix, y_file)
    log(f"M = {cnt(len(y))}: {cnt(y.sum())} cases, {cnt(len(y) - y.sum())} controls")
    t0 = time.time()
    blocks = build_blocks_from_grm(A, y, corr_threshold=corr_threshold,
                                   max_block_size=max_block_size, verbose=False)
    log(f"blocks built in {time.time() - t0:.0f} s")
    summarize_blocks(blocks, log=log)
    for path in king:
        king_crosscheck(path, A, iids, blocks["labels"], log=log)
    save_blocks(blocks, f"{out}_blocks.npz")
    log(f"wrote {out}_blocks.npz")
    log.save(f"{out}_blocks_summary.txt")
    return blocks


def _sampler_options() -> dict:
    """sample_posterior keyword arguments that are sampler settings, with defaults and annotations."""
    import inspect
    from geneticinfo import sample_posterior
    skip = {"L", "y", "blocks", "progress_bar", "corr_threshold"}
    return {n: p for n, p in inspect.signature(sample_posterior).parameters.items()
            if n not in skip and p.kind == p.KEYWORD_ONLY}


def run_sampler(blocks_file: str, *, out: str = "samples", **settings) -> dict:
    """
    Run sample_posterior() on saved blocks.  settings: any sample_posterior
    keyword argument (n_chains, n_warmup, n_samples, seed, mu_prior_scale,
    mu_prior_df, p_prior_conc, slice_w, n_blas_threads, omit_singletons,
    use_* options, ...).  Unspecified settings take sample_posterior defaults.

    Writes <out>_samples.npz (draws of the global parameters, the settings
    used and an SDC-thresholded block summary; aggregate) and
    <out>_sample_log.txt.
    """
    import contextlib, io
    from geneticinfo import load_blocks, sample_posterior, save_samples
    opts = _sampler_options()
    unknown = set(settings) - set(opts)
    if unknown:
        raise ValueError(f"unknown sampler settings: {sorted(unknown)}")
    used = {n: settings.get(n, p.default) for n, p in opts.items()}
    log = SDCLog()
    log(f"sample: blocks={os.path.basename(blocks_file)}")
    log("settings: " + ", ".join(f"{k}={v}" for k, v in used.items()))
    blocks = load_blocks(blocks_file)
    sbi = sdc_block_info(blocks["block_info"])
    log(f"blocks: M={sbi['M']}, n_blocks={sbi['n_blocks']}, corr_threshold={sbi['corr_threshold']}")
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):   # library prints unthresholded counts
        result = sample_posterior(None, None, blocks=blocks, progress_bar=False, **used)
    log(f"sampling wall time {time.time() - t0:.0f} s")
    save_samples(result, f"{out}_samples.npz", settings={"blocks_file": os.path.basename(blocks_file), **used},
                 block_info=sbi)
    log(f"wrote {out}_samples.npz")
    log.save(f"{out}_sample_log.txt")
    return result


def summarize_samples(samples_file: str, *, out: str | None = None,
                      title: str | None = None) -> dict:
    """
    Posterior summary and plots from a samples file written by run_sampler().
    Writes <out>_summary.txt and <out>_{posterior,trace,pairs}.png.
    """
    import contextlib, io
    import matplotlib
    matplotlib.use("Agg")
    from geneticinfo import load_samples, summarize_and_plot, plot_trace, plot_pairs
    out = out or os.path.basename(samples_file).replace("_samples.npz", "")
    label = os.path.basename(out)
    result = load_samples(samples_file)
    log = SDCLog()
    log(f"summarize: {os.path.basename(samples_file)}")
    st = result.get("settings", {})
    if st:
        log("settings: " + ", ".join(f"{k}={v}" for k, v in st.items()))
    bi = result.get("block_info", {})
    if bi:
        log(f"blocks: M={bi.get('M')}, n_blocks={bi.get('n_blocks')}, "
            f"corr_threshold={bi.get('corr_threshold')}; sizes: " +
            ", ".join(f"{s}:{n}" for s, n in sorted(bi.get("sizes_summary", {}).items())))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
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
    log(f"wrote {out}_summary.txt, {out}_posterior.png, {out}_trace.png, {out}_pairs.png")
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

    b = sub.add_parser("blocks", help="blocks of relatives from a GRM")
    b.add_argument("--grm", required=True, help="plink2 .rel.bin/.rel.id prefix")
    b.add_argument("--y", required=True, help="IID y file")
    b.add_argument("--thr", type=float, default=0.03, help="corr_threshold")
    b.add_argument("--max-block-size", type=int)
    b.add_argument("--king", nargs="*", default=[])
    b.add_argument("--out", required=True)

    m = sub.add_parser("sample", help="posterior sampling on saved blocks; every "
                       "sample_posterior setting is an option")
    m.add_argument("--blocks", required=True, help="<prefix>_blocks.npz")
    m.add_argument("--out", required=True)
    for name, p in _sampler_options().items():
        flag = "--" + name.replace("_", "-")
        ann = str(p.annotation)
        if "bool" in ann:
            m.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                           help=f"default {p.default}")
        else:
            typ = int if "int" in ann and "float" not in ann else float
            m.add_argument(flag, type=typ, default=argparse.SUPPRESS, help=f"default {p.default}")

    z = sub.add_parser("summarize", help="posterior summary and plots")
    z.add_argument("--samples", required=True, help="<prefix>_samples.npz")
    z.add_argument("--out")
    z.add_argument("--title")

    a = vars(ap.parse_args(argv))
    cmd = a.pop("cmd")
    if cmd == "select":
        select_case_control(a["pheno"], a["status_col"], a["case"], a["control"],
                            keep=tuple(a["keep"]), psam=a["psam"], ratio=a["ratio"],
                            seed=a["seed"], out=a["out"])
    elif cmd == "blocks":
        make_blocks(a["grm"], a["y"], corr_threshold=a["thr"], max_block_size=a["max_block_size"],
                    king=tuple(a["king"]), out=a["out"])
    elif cmd == "sample":
        blocks_file, out = a.pop("blocks"), a.pop("out")
        run_sampler(blocks_file, out=out, **a)
    else:
        summarize_samples(a["samples"], out=a["out"], title=a["title"])


if __name__ == "__main__":
    main()
