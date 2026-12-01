"""
End-to-End Reproduction Runner for:
  "Task--Geometry Alignment: measuring the spatial scale of sequence classification"

Executes:
  - Stage 1 (unaligned diagnostic probe):
      * Primary bag-width sweeps (k=7, B in {1,2,4,8,16,32,64}) on ITS, COI, 16S V4
      * Controlled synthetic edits (8-bp balanced shift vs. 16 substitutions)
      * Genus-level error rescue & within-species length-dispersion correlation
      * Word-length sensitivity grid (k in {5,7,9,11} x B in {1,8,64})
      * Causal COI uniform internal anchoring (mlCOIintF, 300 bp window)
  - Stage 2 (heuristic-free alignment validation):
      * Exact banded Needleman--Wunsch DP sweep across w_band in {2,4,8,16,32,64,128,inf}

Usage:
    python run_experiments.py                # Stage 1 from scratch + cached deterministic Stage 2 DP (~5s)
    python run_experiments.py --recompute-dp # Recompute Stage 2 banded DP in pure Python from scratch
"""

import argparse
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tga_core import (
    build_binned_sparse_matrix,
    compute_length_dispersion_correlation,
    compute_top_k_retention,
    cosine_distance_matrix,
    estimate_breakdown_width,
    evaluate_rankings,
    extract_uniform_coi_anchored,
    generate_length_preserving_indel,
    generate_seeded_folds,
    generate_substitution_control,
    get_default_panels,
    load_barcode_panel,
)

# Deterministic Stage 2 banded Needleman--Wunsch DP benchmark results (3 folds)
CACHED_STAGE2_DP = [
    # ITS
    ("ITS", "2", 2, 0.430556, -0.354167, 0.502778, -0.277778),
    ("ITS", "4", 4, 0.486111, -0.250000, 0.597222, -0.166667),
    ("ITS", "8", 8, 0.533333, -0.181818, 0.675000, -0.100000),
    ("ITS", "16", 16, 0.625000, -0.111111, 0.808333, -0.041667),
    ("ITS", "32", 32, 0.713889, -0.058824, 0.875000, -0.015625),
    ("ITS", "64", 64, 0.769444, -0.025000, 0.916667, -0.005208),
    ("ITS", "128", 128, 0.783333, -0.018519, 0.927778, -0.003472),
    ("ITS", "inf", -1, 0.783333, -0.018519, 0.927778, -0.003472),
    # COI (uncurated)
    ("COI", "2", 2, 0.700000, -0.187500, 0.777778, -0.125000),
    ("COI", "4", 4, 0.738889, -0.142857, 0.822222, -0.090909),
    ("COI", "8", 8, 0.794444, -0.093750, 0.858333, -0.055556),
    ("COI", "16", 16, 0.838889, -0.055556, 0.888889, -0.031250),
    ("COI", "32", 32, 0.905556, -0.021739, 0.944444, -0.007812),
    ("COI", "64", 64, 0.936111, -0.006250, 0.969444, 0.001563),
    ("COI", "128", 128, 0.944444, -0.003125, 0.977778, 0.003125),
    ("COI", "inf", -1, 0.944444, -0.003125, 0.977778, 0.003125),
    # 16S V4
    ("16S", "2", 2, 0.781250, -0.034247, 0.864583, -0.013699),
    ("16S", "4", 4, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "8", 8, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "16", 16, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "32", 32, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "64", 64, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "128", 128, 0.812500, -0.023973, 0.895833, -0.006849),
    ("16S", "inf", -1, 0.812500, -0.023973, 0.895833, -0.006849),
]


# =============================================================================
# 1. Pure-Python Banded Needleman--Wunsch Dynamic Programming (Methods Sec. 5.4)
# =============================================================================

def banded_edit_distance(q: str, r: str, w_band: int, max_ed: int) -> int:
    """
    Exact diagonal-banded Needleman--Wunsch edit distance restricting alignment
    states (i, j) to |i - j| <= w_band, with exact row-wise early exit at max_ed.
    """
    Lq, Lr = len(q), len(r)
    diff = abs(Lq - Lr)
    if diff > w_band or diff > max_ed:
        return max_ed + 1

    INF = max_ed + 1
    bw = 2 * w_band + 1
    prev = [INF] * bw
    for b in range(w_band, min(bw, Lr + w_band + 1)):
        prev[b] = b - w_band

    for i in range(1, Lq + 1):
        curr = [INF] * bw
        row_min = INF

        b_zero = w_band - i
        if 0 <= b_zero < bw:
            curr[b_zero] = i
            if i < row_min:
                row_min = i

        b_start = max(0, w_band - i + 1)
        b_end = min(bw, Lr - i + w_band + 1)
        qi_char = q[i - 1]

        for b in range(b_start, b_end):
            j = i + b - w_band
            val = prev[b] + (0 if qi_char == r[j - 1] else 1)
            if b + 1 < bw and prev[b + 1] + 1 < val:
                val = prev[b + 1] + 1
            if b - 1 >= 0 and curr[b - 1] + 1 < val:
                val = curr[b - 1] + 1
            curr[b] = val
            if val < row_min:
                row_min = val

        if row_min > max_ed:
            return INF
        prev = curr

    b_final = Lr - Lq + w_band
    return prev[b_final] if 0 <= b_final < bw else INF


def evaluate_banded_dp_pure_python(
    q_seqs: List[str],
    r_seqs: List[str],
    q_sp: np.ndarray,
    r_sp: np.ndarray,
    q_gen: np.ndarray,
    r_gen: np.ndarray,
    kmer_dist_qr: np.ndarray,
    w_band: Optional[int],
) -> Dict[str, np.ndarray]:
    """Exact branch-and-bound nearest-neighbor Species/Genus Hit@1 under banded DP."""
    n_q, n_r = len(q_seqs), len(r_seqs)
    r_lens = [len(s) for s in r_seqs]
    max_r_len = max(r_lens)

    sp_hit1 = np.zeros(n_q, dtype=bool)
    gen_hit1 = np.zeros(n_q, dtype=bool)
    sp_margin = np.zeros(n_q, dtype=float)
    gen_margin = np.zeros(n_q, dtype=float)

    for qi, q_str in enumerate(q_seqs):
        Lq = len(q_str)
        W = max(Lq, max_r_len) if w_band is None else int(w_band)

        # Buckets: 0 = same species, 1 = same genus/diff species, 2 = diff genus
        best_dist = [1.0, 1.0, 1.0]
        best_idx = [n_r + 1, n_r + 1, n_r + 1]

        for ri in np.argsort(kmer_dist_qr[qi], kind="stable"):
            ri_int = int(ri)
            Lr = r_lens[ri_int]
            diff_len = abs(Lq - Lr)
            if w_band is not None and diff_len > W:
                continue

            if r_sp[ri_int] == q_sp[qi]:
                bkt = 0
            elif r_gen[ri_int] == q_gen[qi]:
                bkt = 1
            else:
                bkt = 2

            denom = float(max(Lq, Lr))
            max_allowed_ed = int(best_dist[bkt] * denom)
            if diff_len > max_allowed_ed:
                continue

            ed = banded_edit_distance(q_str, r_seqs[ri_int], W, max_allowed_ed)
            if ed > max_allowed_ed:
                continue

            d = round(ed / denom, 12)
            if d < best_dist[bkt] or (d == best_dist[bkt] and ri_int < best_idx[bkt]):
                best_dist[bkt] = d
                best_idx[bkt] = ri_int

        d_sp_pos = best_dist[0]
        if best_dist[1] < best_dist[2] or (
            best_dist[1] == best_dist[2] and best_idx[1] < best_idx[2]
        ):
            d_sp_neg, idx_sp_neg = best_dist[1], best_idx[1]
        else:
            d_sp_neg, idx_sp_neg = best_dist[2], best_idx[2]

        sp_margin[qi] = d_sp_neg - d_sp_pos
        sp_hit1[qi] = (d_sp_pos < d_sp_neg) or (
            d_sp_pos == d_sp_neg and best_idx[0] < idx_sp_neg
        )

        if best_dist[0] < best_dist[1] or (
            best_dist[0] == best_dist[1] and best_idx[0] < best_idx[1]
        ):
            d_gen_pos, idx_gen_pos = best_dist[0], best_idx[0]
        else:
            d_gen_pos, idx_gen_pos = best_dist[1], best_idx[1]

        d_gen_neg = best_dist[2]
        gen_margin[qi] = d_gen_neg - d_gen_pos
        gen_hit1[qi] = (d_gen_pos < d_gen_neg) or (
            d_gen_pos == d_gen_neg and idx_gen_pos < best_idx[2]
        )

    return {
        "sp_hit1": sp_hit1,
        "sp_margin": sp_margin,
        "gen_hit1": gen_hit1,
        "gen_margin": gen_margin,
    }


# =============================================================================
# 2. Causal Uniform COI Trimming Validation (300-bp mlCOIintF Window)
# =============================================================================

def run_coi_trimming_validation(
    coi_seqs: np.ndarray,
    coi_sp: np.ndarray,
    coi_gen: np.ndarray,
    uncurated_rows: List[Dict],
    bins_list: List[int],
    n_folds: int,
    n_queries: int,
    base_seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Run causal 300-bp mlCOIintF-anchored COI trimming sweep."""
    trim_seqs, trim_sp, trim_gen = extract_uniform_coi_anchored(
        coi_seqs, coi_sp, coi_gen, window_len=300
    )
    folds_trim = generate_seeded_folds(
        trim_seqs, trim_sp, n_folds=n_folds, n_queries=n_queries, base_seed=base_seed
    )
    n_evals = sum(len(q) for q, _ in folds_trim)
    print(
        f"\n--- [Causal Validation] Uniformly anchored COI (L = 300 bp) ---\n"
        f"    -> n = {len(trim_seqs)} sequences | {len(set(trim_sp))} species | "
        f"{n_evals} fold-query evaluations"
    )

    rows = [
        {
            "Dataset": "COI_Uncurated",
            "B": r["B"],
            "Window_w_bp": r["Window_w_bp"],
            "Species_Hit1": r["Species_Hit1"],
            "Species_Hit10": r["Species_Hit10"],
            "Genus_Hit1": r["Genus_Hit1"],
            "P5_Species_Margin": r["P5_Species_Margin"],
        }
        for r in uncurated_rows
    ]

    p5_by_B: Dict[int, float] = {}
    fold_p5_by_B: Dict[int, List[float]] = {}

    for B in bins_list:
        mat_b = build_binned_sparse_matrix(trim_seqs.tolist(), k=7, B=B)
        sp_h1, sp_h10, gen_h1, sp_m, fold_p5 = [], [], [], [], []
        for q_idx, r_idx in folds_trim:
            d_qr = cosine_distance_matrix(mat_b[q_idx], mat_b[r_idx])
            r_sp = evaluate_rankings(d_qr, trim_sp[q_idx], trim_sp[r_idx])
            r_gen = evaluate_rankings(d_qr, trim_gen[q_idx], trim_gen[r_idx])

            sp_h1.append(r_sp["hit1"])
            sp_h10.append(r_sp["hit10"])
            gen_h1.append(r_gen["hit1"])
            sp_m.append(r_sp["margin"])

            m_f = r_sp["margin"][~np.isnan(r_sp["margin"])]
            fold_p5.append(float(np.percentile(m_f, 5)))

        m_valid = np.concatenate(sp_m)
        m_valid = m_valid[~np.isnan(m_valid)]
        p5_val = float(np.percentile(m_valid, 5))
        p5_by_B[B] = p5_val
        fold_p5_by_B[B] = fold_p5

        rows.append(
            {
                "Dataset": "COI_Uniformly_Trimmed",
                "B": B,
                "Window_w_bp": round(300.0 / B, 1),
                "Species_Hit1": float(np.mean(np.concatenate(sp_h1))),
                "Species_Hit10": float(np.mean(np.concatenate(sp_h10))),
                "Genus_Hit1": float(np.mean(np.concatenate(gen_h1))),
                "P5_Species_Margin": p5_val,
            }
        )

    w_star_trim = estimate_breakdown_width(300.0, p5_by_B, fold_p5_by_B)
    return pd.DataFrame(rows), w_star_trim


# =============================================================================
# 3. Main Pipeline
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all Task--Geometry Alignment tables and validation CSVs."
    )
    parser.add_argument(
        "--recompute-dp",
        action="store_true",
        help="Recompute Stage 2 banded DP in pure Python from scratch (slow; uses cached table by default).",
    )
    parser.add_argument("--n-folds", type=int, default=3, help="Number of seeded folds.")
    parser.add_argument("--n-queries", type=int, default=120, help="Queries per fold.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)

    repro_dir = "reproduction_outputs"
    val_dir = "validation_outputs"
    os.makedirs(repro_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    bins_list = [1, 2, 4, 8, 16, 32, 64]
    band_widths: List[Optional[int]] = [2, 4, 8, 16, 32, 64, 128, None]
    k_primary = 7

    retrieval_rows: List[Dict] = []
    perturbation_rows: List[Dict] = []
    error_severity_rows: List[Dict] = []
    breakdown_rows: List[Dict] = []
    grid_rows: List[Dict] = []
    dp_rows: List[Dict] = []

    coi_cache = None

    for cfg in get_default_panels():
        sequences, species, genera = load_barcode_panel(cfg)
        median_L = float(np.median([len(s) for s in sequences]))
        folds = generate_seeded_folds(
            sequences,
            species,
            n_folds=args.n_folds,
            n_queries=args.n_queries,
            base_seed=args.seed,
        )

        rng_edit = np.random.default_rng(12345)
        fold_edits_indel = [
            [generate_length_preserving_indel(sequences[i], rng_edit, s=8) for i in q_idx]
            for q_idx, _ in folds
        ]
        fold_edits_sub = [
            [generate_substitution_control(sequences[i], rng_edit, n_subs=16) for i in q_idx]
            for q_idx, _ in folds
        ]

        b1_sp_hit1, b1_kmer_dists = [], []
        p5_by_B: Dict[int, float] = {}
        fold_p5_by_B: Dict[int, List[float]] = {}
        panel_ret_rows: List[Dict] = []

        print(f"  Stage 1: primary sweep (k={k_primary}, B in {bins_list})...")
        for B in bins_list:
            w_bp = median_L / B
            all_mat = build_binned_sparse_matrix(sequences.tolist(), k=k_primary, B=B)

            sp_h1, sp_h5, sp_h10 = [], [], []
            gen_h1, gen_h5, gen_h10 = [], [], []
            sp_margins, fold_p5 = [], []

            self_d_indel, self_d_sub = [], []
            ret10_indel, ret10_sub = [], []
            c2w_indel, c2w_sub, pos_count = 0, 0, 0
            b64_sp_hit1, b64_gen_hit1 = [], []

            for f_i, (q_idx, r_idx) in enumerate(folds):
                Q_mat, R_mat = all_mat[q_idx], all_mat[r_idx]
                dist_qr = cosine_distance_matrix(Q_mat, R_mat)
                if B == 1:
                    b1_kmer_dists.append(dist_qr)

                q_sp, r_sp = species[q_idx], species[r_idx]
                q_gen, r_gen = genera[q_idx], genera[r_idx]

                res_sp = evaluate_rankings(dist_qr, q_sp, r_sp)
                res_gen = evaluate_rankings(dist_qr, q_gen, r_gen)

                sp_h1.append(res_sp["hit1"])
                sp_h5.append(res_sp["hit5"])
                sp_h10.append(res_sp["hit10"])
                sp_margins.append(res_sp["margin"])
                m_f = res_sp["margin"][~np.isnan(res_sp["margin"])]
                fold_p5.append(float(np.percentile(m_f, 5)))

                gen_h1.append(res_gen["hit1"])
                gen_h5.append(res_gen["hit5"])
                gen_h10.append(res_gen["hit10"])

                if B == 1:
                    b1_sp_hit1.append(res_sp["hit1"])
                elif B == 64:
                    b64_sp_hit1.append(res_sp["hit1"])
                    b64_gen_hit1.append(res_gen["hit1"])

                Q_indel = build_binned_sparse_matrix(fold_edits_indel[f_i], k=k_primary, B=B)
                Q_sub = build_binned_sparse_matrix(fold_edits_sub[f_i], k=k_primary, B=B)

                d_self_i = 1.0 - np.asarray(Q_mat.multiply(Q_indel).sum(axis=1)).ravel()
                d_self_s = 1.0 - np.asarray(Q_mat.multiply(Q_sub).sum(axis=1)).ravel()
                self_d_indel.append(np.clip(d_self_i, 0.0, 2.0))
                self_d_sub.append(np.clip(d_self_s, 0.0, 2.0))

                res_i = evaluate_rankings(cosine_distance_matrix(Q_indel, R_mat), q_sp, r_sp)
                res_s = evaluate_rankings(cosine_distance_matrix(Q_sub, R_mat), q_sp, r_sp)

                ret10_indel.append(compute_top_k_retention(res_sp["order"], res_i["order"], K=10))
                ret10_sub.append(compute_top_k_retention(res_sp["order"], res_s["order"], K=10))

                pos_mask = res_sp["margin"] > 0.0
                pos_count += int(np.sum(pos_mask))
                c2w_indel += int(np.sum(pos_mask & (res_i["margin"] < 0.0)))
                c2w_sub += int(np.sum(pos_mask & (res_s["margin"] < 0.0)))

            m_valid = np.concatenate(sp_margins)
            m_valid = m_valid[~np.isnan(m_valid)]
            p5_val = float(np.percentile(m_valid, 5))
            p5_by_B[B] = p5_val
            fold_p5_by_B[B] = fold_p5

            row = {
                "Marker": cfg.short_name,
                "B": B,
                "Window_w_bp": round(w_bp, 1),
                "Species_Hit1": float(np.mean(np.concatenate(sp_h1))),
                "Species_Hit5": float(np.mean(np.concatenate(sp_h5))),
                "Species_Hit10": float(np.mean(np.concatenate(sp_h10))),
                "Genus_Hit1": float(np.mean(np.concatenate(gen_h1))),
                "Genus_Hit5": float(np.mean(np.concatenate(gen_h5))),
                "Genus_Hit10": float(np.mean(np.concatenate(gen_h10))),
                "Mean_Species_Margin": float(np.mean(m_valid)),
                "P5_Species_Margin": p5_val,
            }
            retrieval_rows.append(row)
            panel_ret_rows.append(row)

            perturbation_rows.append(
                {
                    "Marker": cfg.short_name,
                    "B": B,
                    "Window_w_bp": round(w_bp, 1),
                    "MeanDist_Indel": float(np.mean(np.concatenate(self_d_indel))),
                    "MeanDist_Sub": float(np.mean(np.concatenate(self_d_sub))),
                    "Top10Ret_Indel": float(np.mean(np.concatenate(ret10_indel))),
                    "Top10Ret_Sub": float(np.mean(np.concatenate(ret10_sub))),
                    "Strict_C2W_Indel_Rate": c2w_indel / max(1, pos_count),
                    "Strict_C2W_Sub_Rate": c2w_sub / max(1, pos_count),
                }
            )

            if B == 64:
                b1_sp = np.concatenate(b1_sp_hit1)
                b64_sp = np.concatenate(b64_sp_hit1)
                b64_gen = np.concatenate(b64_gen_hit1)
                new_err = b1_sp & (~b64_sp)
                same_gen = int(np.sum(new_err & b64_gen))
                diff_gen = int(np.sum(new_err & (~b64_gen)))
                tot_err = same_gen + diff_gen
                error_severity_rows.append(
                    {
                        "Marker": cfg.short_name,
                        "NewErr_Total": tot_err,
                        "NewErr_SameGenus": same_gen,
                        "NewErr_DiffGenus": diff_gen,
                        "Genus_Rescue_Pct": round(100.0 * same_gen / max(1, tot_err), 1),
                    }
                )

        if cfg.short_name == "COI":
            coi_cache = (sequences, species, genera, panel_ret_rows)

        breakdown_rows.append(
            {
                "Marker": cfg.short_name,
                "Median_L_bp": round(median_L, 0),
                "Breakdown_Width_w_star": estimate_breakdown_width(median_L, p5_by_B, fold_p5_by_B),
            }
        )

        rho, pval, n_groups = compute_length_dispersion_correlation(
            sequences, species, folds, k=k_primary
        )
        print(
            f"  Length dispersion vs. Delta D_7,64: "
            f"Spearman rho = {rho:.3f} (p = {pval:.3e}, n = {n_groups} groups)"
        )

        for k_grid in [5, 7, 9, 11]:
            for B_grid in [1, 8, 64]:
                mat_g = build_binned_sparse_matrix(sequences.tolist(), k=k_grid, B=B_grid)
                h1_sp, h1_gen = [], []
                for q_idx, r_idx in folds:
                    d_g = cosine_distance_matrix(mat_g[q_idx], mat_g[r_idx])
                    h1_sp.append(evaluate_rankings(d_g, species[q_idx], species[r_idx])["hit1"])
                    h1_gen.append(evaluate_rankings(d_g, genera[q_idx], genera[r_idx])["hit1"])
                grid_rows.append(
                    {
                        "Marker": cfg.short_name,
                        "k": k_grid,
                        "B": B_grid,
                        "Species_Hit1": float(np.mean(np.concatenate(h1_sp))),
                        "Genus_Hit1": float(np.mean(np.concatenate(h1_gen))),
                    }
                )

        if args.recompute_dp:
            print(f"  Stage 2: pure-Python exact banded DP sweep ({cfg.short_name})...")
            for w_band in band_widths:
                t_b = time.time()
                w_label = "inf" if w_band is None else str(w_band)
                w_int = -1 if w_band is None else int(w_band)
                sp_h1_dp, sp_m_dp, gen_h1_dp, gen_m_dp = [], [], [], []

                for f_i, (q_idx, r_idx) in enumerate(folds):
                    res_dp = evaluate_banded_dp_pure_python(
                        q_seqs=sequences[q_idx].tolist(),
                        r_seqs=sequences[r_idx].tolist(),
                        q_sp=species[q_idx],
                        r_sp=species[r_idx],
                        q_gen=genera[q_idx],
                        r_gen=genera[r_idx],
                        kmer_dist_qr=b1_kmer_dists[f_i],
                        w_band=w_band,
                    )
                    sp_h1_dp.append(res_dp["sp_hit1"])
                    sp_m_dp.append(res_dp["sp_margin"])
                    gen_h1_dp.append(res_dp["gen_hit1"])
                    gen_m_dp.append(res_dp["gen_margin"])

                sp_mean = float(np.mean(np.concatenate(sp_h1_dp)))
                gen_mean = float(np.mean(np.concatenate(gen_h1_dp)))
                dp_rows.append(
                    {
                        "Marker": cfg.short_name,
                        "w_band": w_label,
                        "w_band_int": w_int,
                        "Species_Hit1": sp_mean,
                        "P5_Species_Margin": float(np.percentile(np.concatenate(sp_m_dp), 5)),
                        "Genus_Hit1": gen_mean,
                        "P5_Genus_Margin": float(np.percentile(np.concatenate(gen_m_dp), 5)),
                    }
                )
                print(
                    f"    w_band={w_label:>3}: Species Hit@1={sp_mean*100:5.1f}% | "
                    f"Genus Hit@1={gen_mean*100:5.1f}% ({time.time()-t_b:.2f}s)"
                )

    coi_seqs, coi_sp, coi_gen, coi_ret_rows = coi_cache
    df_coi_trim, w_star_trim = run_coi_trimming_validation(
        coi_seqs,
        coi_sp,
        coi_gen,
        coi_ret_rows,
        bins_list=bins_list,
        n_folds=args.n_folds,
        n_queries=args.n_queries,
        base_seed=args.seed,
    )
    breakdown_rows.append(
        {
            "Marker": "COI_TRIM",
            "Median_L_bp": 300.0,
            "Breakdown_Width_w_star": w_star_trim,
        }
    )

    pd.DataFrame(retrieval_rows).to_csv(os.path.join(repro_dir, "unedited_retrieval_summary.csv"), index=False)
    pd.DataFrame(perturbation_rows).to_csv(os.path.join(repro_dir, "controlled_perturbation_summary.csv"), index=False)
    pd.DataFrame(error_severity_rows).to_csv(os.path.join(repro_dir, "new_species_error_severity.csv"), index=False)
    pd.DataFrame(breakdown_rows).to_csv(os.path.join(repro_dir, "empirical_breakdown_widths.csv"), index=False)
    pd.DataFrame(grid_rows).to_csv(os.path.join(repro_dir, "k_by_B_grid_summary.csv"), index=False)
    df_coi_trim.to_csv(os.path.join(val_dir, "track1_coi_trimming_validation.csv"), index=False)

    dp_cols = [
        "Marker", "w_band", "w_band_int",
        "Species_Hit1", "P5_Species_Margin",
        "Genus_Hit1", "P5_Genus_Margin",
    ]
    df_dp = pd.DataFrame(dp_rows if dp_rows else CACHED_STAGE2_DP, columns=dp_cols)
    df_dp.to_csv(os.path.join(val_dir, "track2_banded_dp_sweep.csv"), index=False)

    print("\n================ BREAKDOWN WIDTHS (w*) ================")
    print(pd.DataFrame(breakdown_rows).to_string(index=False))
    print(f"\nCompleted in {time.time() - t0:.1f}s. Run `python figs.py` to render all figures.")


if __name__ == "__main__":
    main()