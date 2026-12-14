"""
Check that build_blocks_from_grm(A, y) reproduces build_blocks(L, y) on
simulated data (A = L L^T), including the posterior for a fixed seed, and
that save/load of blocks and samples round-trips, and
that read_plink2_rel_bin round-trips a plink2-format square binary GRM.

Run: /home/pmckeigue/venv/bin/python3 test_build_blocks_from_grm.py
"""
import os
import tempfile
import numpy as np

from geneticinfo import (build_blocks, build_blocks_from_grm, sample_posterior,
                         save_blocks, load_blocks, save_samples, load_samples)
from geneticinfo_functions import simulate_casecontrol_related
from grm_functions import read_plink2_rel_bin


def block_signature(blocks):
    gb = blocks["gb"]
    return {s: gb.L_by_size[s].shape[0] for s in gb.sizes}


def main():
    y, A, L, info = simulate_casecontrol_related(
        n_fullsib_pairs=40_000, n_fullsib_trips=20_000, n_halfsib_pairs=4_000,
        n_unrelated=400, K=0.01, mu=2.0, seed=7,
    )
    L = np.asarray(L, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    A = L @ L.T
    print(f"M = {len(y)}")

    for thr in (0.0, 0.05):
        b1 = build_blocks(L, y, corr_threshold=thr)
        b2 = build_blocks_from_grm(A, y, corr_threshold=max(thr, 1e-12))
        assert block_signature(b1) == block_signature(b2), (thr, block_signature(b1), block_signature(b2))
        # same multiset of y within each block size
        for s in b1["gb"].sizes:
            y1 = np.sort(b1["y_perm"][b1["gb"].idx_by_size[s]].reshape(-1, s).sum(1))
            y2 = np.sort(b2["y_perm"][b2["gb"].idx_by_size[s]].reshape(-1, s).sum(1))
            assert np.array_equal(y1, y2), s
        # within-block correlation matrices agree up to block order
        for s in b1["gb"].sizes:
            S1 = np.einsum("kij,klj->kil", b1["gb"].L_by_size[s], b1["gb"].L_by_size[s])
            S2 = np.einsum("kij,klj->kil", b2["gb"].L_by_size[s], b2["gb"].L_by_size[s])
            assert np.allclose(np.sort(S1.ravel()), np.sort(S2.ravel()), atol=1e-8), s
        print(f"threshold {thr}: block structures agree; chol methods {b2['chol_methods']}")

    # perm maps back to original rows
    b2 = build_blocks_from_grm(A, y, corr_threshold=0.05, verbose=False)
    assert np.array_equal(b2["y_perm"], y[b2["perm"]])

    # posterior: both block structures give similar mu (sampler is stochastic
    # in block order, so compare summaries rather than draws)
    kw = dict(n_chains=2, n_warmup=300, n_samples=600, seed=1, progress_bar=False)
    r1 = sample_posterior(L, y, blocks=build_blocks(L, y, corr_threshold=0.05), **kw)
    r2 = sample_posterior(L, y, blocks=b2, **kw)
    m1, m2 = np.median(r1["mu_all"]), np.median(r2["mu_all"])
    s1 = np.std(r1["mu_all"])
    print(f"posterior median mu: from L {m1:.3f}, from GRM {m2:.3f} (sd {s1:.3f})")
    assert abs(m1 - m2) < 0.5 * s1 + 0.1

    # save_blocks / load_blocks: same blocks; identical draws for the GRM path
    with tempfile.TemporaryDirectory() as d:
        for name, b in (("L", build_blocks(L, y, corr_threshold=0.05)), ("GRM", b2)):
            f = os.path.join(d, f"{name}_blocks.npz")
            save_blocks(b, f)
            bl = load_blocks(f)
            assert block_signature(bl) == block_signature(b), name
            for s in b["gb"].sizes:
                ya = np.sort(b["y_perm"][b["gb"].idx_by_size[s]].reshape(-1, s).sum(1))
                yb = np.sort(bl["y_perm"][bl["gb"].idx_by_size[s]].reshape(-1, s).sum(1))
                assert np.array_equal(ya, yb), (name, s)
        r3 = sample_posterior(None, None, blocks=load_blocks(f), **kw)
        assert np.array_equal(r3["mu_chains"], r2["mu_chains"])
        # save_samples / load_samples
        f = os.path.join(d, "samples.npz")
        save_samples(r2, f, settings=kw)
        r4 = load_samples(f)
        assert np.array_equal(r4["mu_chains"], r2["mu_chains"])
        assert np.array_equal(r4["chain_dicts"][1]["ll"], r2["chain_dicts"][1]["ll"])
        assert r4["cfg"] == r2["cfg"] and r4["mu_prior_df"] == r2["mu_prior_df"]
    print("save/load blocks and samples: OK")

    # plink2 square bin round trip
    with tempfile.TemporaryDirectory() as d:
        pre = os.path.join(d, "t")
        n = 50
        Asub = np.ascontiguousarray(A[:n, :n])
        Asub.tofile(pre + ".rel.bin")
        with open(pre + ".rel.id", "w") as f:
            f.write("#FID\tIID\n")
            for i in range(n):
                f.write(f"{i}\tS{i}\n")
        A2, iids = read_plink2_rel_bin(pre)
        assert iids[0] == "S0" and len(iids) == n and np.array_equal(np.asarray(A2), Asub)
    print("read_plink2_rel_bin: OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
