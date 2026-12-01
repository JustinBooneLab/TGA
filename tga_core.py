"""
Core data preparation, position-binned canonical k-mer representation,
controlled edits, evaluation metrics, and breakdown-width estimation for:
  "Task--Geometry Alignment: measuring the spatial scale of sequence classification"
"""

import gzip
import os
import re
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr


# =============================================================================
# 1. Dataset Configuration & Pure-Python Acquisition
# =============================================================================

@dataclass
class BarcodePanelConfig:
    name: str
    short_name: str
    min_len: int
    max_len: int
    archive_path: str
    tax_parser: Callable[[str], Tuple[str, str]]
    url: str
    prep_method: str = "filter"
    fasta_path_in_archive: Optional[str] = None
    taxonomy_path_in_archive: Optional[str] = None
    fwd_primer: Optional[str] = None
    rev_primer: Optional[str] = None
    target_size: Optional[int] = None
    max_per_species: Optional[int] = None


def _download_file(url: str, dest_path: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "TGA-Repro/1.0"})
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out)


def _extract_tar_gz(archive_path: str, dest_dir: str) -> None:
    with tarfile.open(archive_path, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(path=dest_dir, filter="data")
        else:
            tar.extractall(path=dest_dir)


def iupac_to_regex(iupac_string: str) -> str:
    iupac_map = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]",
        "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]",
        "H": "[ACT]", "V": "[ACG]", "N": "[ATGC]", "I": "[ATGC]",
    }
    return "".join(iupac_map.get(base, "N") for base in iupac_string)


_INVALID_EPITHETS = {
    "sp", "sp.", "spp", "spp.", "cf", "cf.", "aff", "aff.",
    "uncultured", "environmental", "unidentified", "bacterium",
    "fungus", "endophyte", "isolate", "strain", "voucher", "clone",
}

_INVALID_GENERA = {
    "Uncultured", "Environmental", "Unidentified", "Eukaryote",
    "Fungal", "Bacterium", "Metagenome", "Unknown",
}


def parse_ncbi_taxonomy(header: str) -> Tuple[str, str]:
    """Extract strict binomial (Genus species) and Genus labels from NCBI headers."""
    parts = header.split()
    for i, part in enumerate(parts):
        if (
            i + 1 < len(parts)
            and part[0].isupper()
            and part.isalpha()
            and len(part) > 2
            and part not in _INVALID_GENERA
        ):
            epithet = parts[i + 1].strip(",;:")
            if (
                len(epithet) >= 2
                and epithet[0].islower()
                and epithet.isalpha()
                and epithet not in _INVALID_EPITHETS
            ):
                genus = part
                return f"{genus} {epithet}", genus
    return "Unknown", "Unknown"


def parse_greengenes_taxonomy(header: str) -> Tuple[str, str]:
    """Extract strict binomial (Genus species) and Genus labels from Greengenes strings."""
    matches = re.findall(r"([kpcofgs])__([^;]*)", header)
    tax_map = {match[0]: match[1].strip() for match in matches}
    genus = tax_map.get("g", "").strip("[] ")
    species_part = tax_map.get("s", "").strip("[] ")

    if (
        genus
        and species_part
        and genus.lower() not in _INVALID_EPITHETS
        and species_part.lower() not in _INVALID_EPITHETS
    ):
        return f"{genus} {species_part}", genus
    return "Unknown", "Unknown"


def read_fasta(file_path: str) -> Dict[str, str]:
    """
    Read FASTA (plain or gzipped), normalizing U -> T and deduplicating exact
    duplicate nucleotide sequences before returning {header: sequence}.
    """
    seq_to_header: Dict[str, str] = {}
    opener = gzip.open if file_path.endswith((".gz", ".gzip")) else open
    with opener(file_path, "rt", errors="ignore") as fh:
        header = None
        chunks: List[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    seq_to_header["".join(chunks)] = header
                header = line[1:]
                chunks = []
            else:
                chunks.append(line.upper().replace("U", "T"))
        if header:
            seq_to_header["".join(chunks)] = header
    return {hdr: seq for seq, hdr in seq_to_header.items() if seq and hdr}


def insilico_pcr(
    sequences: Dict[int, str], fwd_primer: str, rev_primer: str
) -> Dict[int, str]:
    """Extract exact in silico PCR amplicons bounded by forward and reverse primers."""
    fragments: Dict[int, str] = {}
    fwd_regex = re.compile(iupac_to_regex(fwd_primer))
    rev_rc = rev_primer.translate(str.maketrans("ATGC", "TACG"))[::-1]
    rev_regex_rc = re.compile(iupac_to_regex(rev_rc))

    for seq_id, seq in sequences.items():
        fwd_match = fwd_regex.search(seq)
        if fwd_match:
            rev_match = rev_regex_rc.search(seq, fwd_match.start())
            if rev_match:
                fragments[seq_id] = seq[fwd_match.start() : rev_match.end()]
    return fragments


def extract_uniform_coi_anchored(
    seqs: np.ndarray,
    species: np.ndarray,
    genera: np.ndarray,
    anchor_motif: str = "GGWACWGGWTGAACWGTWTAYCCYCC",
    window_len: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Anchor COI sequences on the conserved internal mlCOIintF motif and slice
    a uniform downstream coding window to remove 5'/3' curation trimming variation.
    """
    anchor_regex = re.compile(iupac_to_regex(anchor_motif))
    t_seqs, t_sp, t_gen = [], [], []
    for s, sp, gen in zip(seqs, species, genera):
        m = anchor_regex.search(s)
        if m and (m.start() + window_len) <= len(s):
            t_seqs.append(s[m.start() : m.start() + window_len])
            t_sp.append(sp)
            t_gen.append(gen)
    return (
        np.array(t_seqs, dtype=object),
        np.array(t_sp, dtype=object),
        np.array(t_gen, dtype=object),
    )


def get_default_panels() -> List[BarcodePanelConfig]:
    """Return the three canonical barcode panel configurations from the Zenodo archive."""
    return [
        BarcodePanelConfig(
            name="ITS (Fungi) Curated Panel",
            short_name="ITS",
            min_len=200,
            max_len=1000,
            archive_path="ncbi_its_fungi.fasta",
            url="https://zenodo.org/records/17973054/files/ncbi_its_fungi.fasta?download=1",
            tax_parser=parse_ncbi_taxonomy,
            target_size=4097,
        ),
        BarcodePanelConfig(
            name="COI Curated Panel",
            short_name="COI",
            min_len=500,
            max_len=800,
            archive_path="ncbi_coi.fasta",
            url="https://zenodo.org/records/17973054/files/ncbi_coi.fasta?download=1",
            tax_parser=parse_ncbi_taxonomy,
            target_size=4429,
            max_per_species=10,
        ),
        BarcodePanelConfig(
            name="16S V4 (Greengenes Binomial Curated)",
            short_name="16S",
            prep_method="pcr",
            min_len=200,
            max_len=300,
            archive_path="gg_16s_greengenes.tar.gz",
            url="https://zenodo.org/records/17973054/files/gg_16s_greengenes.tar.gz?download=1",
            fasta_path_in_archive="gg_13_8_otus/rep_set/99_otus.fasta",
            taxonomy_path_in_archive="gg_13_8_otus/taxonomy/99_otu_taxonomy.txt",
            fwd_primer="GTGCCAGCMGCCGCGGTAA",
            rev_primer="GGACTACHVGGGTWTCTAAT",
            tax_parser=parse_greengenes_taxonomy,
            target_size=8067,
        ),
    ]


def load_barcode_panel(
    cfg: BarcodePanelConfig, cache_dir: str = "data_cache"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Download (if needed), parse, curate, and return (sequences, species, genera)."""
    print(f"\n--- [Data Prep] {cfg.name} ---")
    os.makedirs(cache_dir, exist_ok=True)
    local_archive = os.path.join(cache_dir, cfg.archive_path)

    if not os.path.exists(local_archive):
        print(f"    -> Downloading {cfg.archive_path} from Zenodo...")
        _download_file(cfg.url, local_archive)

    fasta_to_read = local_archive
    if local_archive.endswith((".tar.gz", ".tgz")) and cfg.fasta_path_in_archive:
        extracted_path = os.path.join(cache_dir, cfg.fasta_path_in_archive)
        if not os.path.exists(extracted_path):
            print("    -> Extracting archive...")
            _extract_tar_gz(local_archive, cache_dir)
        fasta_to_read = extracted_path

    full_db = read_fasta(fasta_to_read)

    tax_map: Dict[str, str] = {}
    if cfg.taxonomy_path_in_archive:
        tax_path = os.path.join(cache_dir, cfg.taxonomy_path_in_archive)
        if os.path.exists(tax_path):
            with open(tax_path, "r") as fh:
                for line in fh:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        tax_map[parts[0]] = parts[1]

    raw_seqs, raw_sp, raw_gen = [], [], []
    for header, seq in full_db.items():
        if any(c not in "ACGT" for c in seq):
            continue
        tax_source = tax_map.get(header.split()[0]) if tax_map else header
        if tax_source:
            sp, gen = cfg.tax_parser(tax_source)
            if sp != "Unknown" and gen != "Unknown":
                raw_seqs.append(seq)
                raw_sp.append(sp)
                raw_gen.append(gen)

    seqs, species, genera = [], [], []
    if cfg.prep_method == "pcr":
        pcr_input = {i: seq for i, seq in enumerate(raw_seqs)}
        pcr_results = insilico_pcr(pcr_input, cfg.fwd_primer, cfg.rev_primer)
        for idx, amplicon in pcr_results.items():
            if cfg.min_len <= len(amplicon) <= cfg.max_len:
                seqs.append(amplicon)
                species.append(raw_sp[idx])
                genera.append(raw_gen[idx])
    else:
        for s, sp, gen in zip(raw_seqs, raw_sp, raw_gen):
            if cfg.min_len <= len(s) <= cfg.max_len:
                seqs.append(s)
                species.append(sp)
                genera.append(gen)

    seqs_np = np.array(seqs, dtype=object)
    sp_np = np.array(species, dtype=object)
    gen_np = np.array(genera, dtype=object)

    if cfg.max_per_species is not None:
        rng = np.random.default_rng(42)
        sp_groups = defaultdict(list)
        for i, s in enumerate(sp_np):
            sp_groups[s].append(i)
        kept = []
        for idxs in sp_groups.values():
            if len(idxs) > cfg.max_per_species:
                kept.extend(
                    rng.choice(idxs, size=cfg.max_per_species, replace=False).tolist()
                )
            else:
                kept.extend(idxs)
        kept = np.sort(kept)
        seqs_np, sp_np, gen_np = seqs_np[kept], sp_np[kept], gen_np[kept]

    if cfg.target_size and len(seqs_np) > cfg.target_size:
        rng = np.random.default_rng(42)
        sp_counts = Counter(sp_np)
        multi_idx = [i for i, s in enumerate(sp_np) if sp_counts[s] >= 2]
        if len(multi_idx) >= cfg.target_size:
            keep_idx = np.sort(rng.choice(multi_idx, size=cfg.target_size, replace=False))
        else:
            rem_idx = [i for i, s in enumerate(sp_np) if sp_counts[s] == 1]
            extra = rng.choice(
                rem_idx, size=cfg.target_size - len(multi_idx), replace=False
            )
            keep_idx = np.sort(np.concatenate([multi_idx, extra]))
        seqs_np, sp_np, gen_np = seqs_np[keep_idx], sp_np[keep_idx], gen_np[keep_idx]

    median_len = float(np.median([len(s) for s in seqs_np]))
    print(
        f"    -> Panel loaded: {len(seqs_np)} sequences (median L = {median_len:.0f} bp) | "
        f"{len(set(sp_np))} species | {len(set(gen_np))} genera"
    )
    return seqs_np, sp_np, gen_np


# =============================================================================
# 2. Position-Binned Canonical k-mer Representation (Methods Sec. 5.2)
# =============================================================================

_BASE_LUT = np.full(256, -1, dtype=np.int64)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("T")] = 3


def encode_canonical_kmers(seq: str, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return canonical k-mer integer codes for forward and reverse-complement strands."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    digits = _BASE_LUT[arr]
    rc_digits = 3 - digits[::-1]

    M = len(seq) - k + 1
    fwd_codes = np.zeros(M, dtype=np.int64)
    rc_codes = np.zeros(M, dtype=np.int64)

    for i in range(k):
        fwd_codes = (fwd_codes << 2) | digits[i : i + M]
        rc_codes = (rc_codes << 2) | rc_digits[i : i + M]

    canon_fwd = np.minimum(fwd_codes, rc_codes[::-1])
    canon_rc = canon_fwd[::-1]
    return canon_fwd, canon_rc


def build_binned_sparse_matrix(
    sequences: List[str], k: int, B: int
) -> sparse.csr_matrix:
    """
    Build L2-normalized position-binned canonical k-mer vectors with orientation
    averaging across forward and reverse-complement strands (B=1 and B=2 identical).
    """
    vocab_size = 4**k
    total_dim = B * vocab_size

    rows, cols, vals = [], [], []
    for row_idx, seq in enumerate(sequences):
        M = len(seq) - k + 1
        if M <= 0:
            continue

        canon_fwd, canon_rc = encode_canonical_kmers(seq, k)
        pos = np.arange(M, dtype=np.float64)
        bins = np.minimum(B - 1, np.floor(B * ((pos + 0.5) / M)).astype(np.int64))

        combined_feats = np.concatenate(
            [bins * vocab_size + canon_fwd, bins * vocab_size + canon_rc]
        )
        uniq_feats, counts = np.unique(combined_feats, return_counts=True)

        rows.append(np.full(len(uniq_feats), row_idx, dtype=np.int32))
        cols.append(uniq_feats)
        vals.append(counts.astype(np.float64) * 0.5)

    mat = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(sequences), total_dim),
    )
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    norms[norms == 0.0] = 1.0
    return sparse.diags(1.0 / norms) @ mat


def cosine_distance_matrix(
    Q_mat: sparse.csr_matrix, R_mat: sparse.csr_matrix
) -> np.ndarray:
    """Compute D_{k,B}(q, r) = 1 - cos(q, r) rounded for exact tie stability."""
    sim = (Q_mat @ R_mat.T).toarray()
    return np.round(np.clip(1.0 - sim, 0.0, 2.0), 12)


# =============================================================================
# 3. Controlled Perturbations, Folds, Evaluation & Breakdown Width (Sec. 5.3)
# =============================================================================

def generate_length_preserving_indel(
    seq: str, rng: np.random.Generator, s: int = 8
) -> str:
    """Insert s random bases near 0.10L and delete s bases near 0.90L (constant L)."""
    L = len(seq)
    p_ins = max(1, int(0.10 * L))
    p_del = max(p_ins + s + 1, int(0.90 * L) - s)

    ins_bases = "".join(rng.choice(["A", "C", "G", "T"], size=s))
    seq_after_del = seq[:p_del] + seq[p_del + s :]
    edited = seq_after_del[:p_ins] + ins_bases + seq_after_del[p_ins:]
    assert len(edited) == L
    return edited


def generate_substitution_control(
    seq: str, rng: np.random.Generator, n_subs: int = 16
) -> str:
    """Mutate n_subs bases uniformly across [0.05L, 0.95L] without shifting coordinates."""
    L = len(seq)
    seq_list = list(seq)
    positions = np.linspace(int(0.05 * L), int(0.95 * L) - 1, n_subs, dtype=int)
    alts = {
        "A": ("C", "G", "T"),
        "C": ("A", "G", "T"),
        "G": ("A", "C", "T"),
        "T": ("A", "C", "G"),
    }
    for p in positions:
        seq_list[p] = rng.choice(alts[seq_list[p]])
    return "".join(seq_list)


def generate_seeded_folds(
    sequences: np.ndarray,
    species: np.ndarray,
    n_folds: int = 3,
    n_queries: int = 120,
    base_seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create seeded query/reference folds guaranteeing >= 1 conspecific in R."""
    sp_to_indices = defaultdict(list)
    for idx, sp in enumerate(species):
        sp_to_indices[sp].append(idx)

    eligible_species = sorted(
        sp for sp, idxs in sp_to_indices.items() if len(idxs) >= 2
    )

    folds = []
    for fold_idx in range(n_folds):
        rng = np.random.default_rng(base_seed + fold_idx * 100)
        candidates = []
        for sp in eligible_species:
            idxs = list(sp_to_indices[sp])
            rng.shuffle(idxs)
            candidates.extend(idxs[1:3])

        candidates_arr = np.array(candidates, dtype=int)
        actual_n = min(n_queries, len(candidates_arr))
        q_idx = np.sort(rng.choice(candidates_arr, size=actual_n, replace=False))
        q_set = set(q_idx.tolist())
        r_idx = np.array([i for i in range(len(sequences)) if i not in q_set], dtype=int)
        folds.append((q_idx, r_idx))
    return folds


def evaluate_rankings(
    dist_mat: np.ndarray,
    q_labels: np.ndarray,
    r_labels: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute Hit@1, Hit@5, Hit@10, and task margins m(q) = d^-(q) - d^+(q)."""
    n_q = dist_mat.shape[0]
    order = np.argsort(dist_mat, axis=1, kind="stable")

    hit1 = np.zeros(n_q, dtype=bool)
    hit5 = np.zeros(n_q, dtype=bool)
    hit10 = np.zeros(n_q, dtype=bool)
    d_pos = np.zeros(n_q, dtype=float)
    d_neg = np.zeros(n_q, dtype=float)

    for i in range(n_q):
        ranked_r = order[i]
        matches = r_labels[ranked_r] == q_labels[i]
        hit1[i] = matches[0]
        hit5[i] = np.any(matches[:5])
        hit10[i] = np.any(matches[:10])

        rel_mask = r_labels == q_labels[i]
        d_pos[i] = np.min(dist_mat[i, rel_mask]) if np.any(rel_mask) else np.nan
        d_neg[i] = np.min(dist_mat[i, ~rel_mask]) if np.any(~rel_mask) else np.nan

    return {
        "order": order,
        "hit1": hit1,
        "hit5": hit5,
        "hit10": hit10,
        "d_pos": d_pos,
        "d_neg": d_neg,
        "margin": d_neg - d_pos,
    }


def compute_top_k_retention(
    order_orig: np.ndarray, order_edit: np.ndarray, K: int = 10
) -> np.ndarray:
    """Compute fraction of top-K reference neighbors preserved after synthetic edit."""
    n_q = order_orig.shape[0]
    ret = np.zeros(n_q, dtype=float)
    for i in range(n_q):
        ret[i] = len(set(order_orig[i, :K]).intersection(order_edit[i, :K])) / float(K)
    return ret


def estimate_breakdown_width(
    median_L: float,
    p5_by_B: Dict[int, float],
    fold_p5_by_B: Dict[int, List[float]],
) -> str:
    """
    Resolve breakdown width w* on B in {1, 4, 8, 16, 32, 64} per Methods Sec. 5.3:
      - If P5(1) >= 0: widest bag scale median(L)/B where P5(B) crosses below 0.
      - If P5(1) < 0: widest bag scale where P5(B) drops below P5(1) beyond
        paired fold variability.
    """
    eval_bins = [b for b in sorted(p5_by_B) if b != 2]
    p5_base = p5_by_B[1]
    fold_base = np.asarray(fold_p5_by_B[1], dtype=float)

    for idx in range(1, len(eval_bins)):
        B = eval_bins[idx]
        prev_B = eval_bins[idx - 1]
        p5_b = p5_by_B[B]

        if p5_base >= 0.0:
            broken = p5_b < 0.0
        else:
            fold_diffs = np.asarray(fold_p5_by_B[B], dtype=float) - fold_base
            sd_diff = float(np.std(fold_diffs, ddof=1)) if len(fold_diffs) > 1 else 0.0
            tol = max(sd_diff, 1e-3)
            broken = (p5_base - p5_b) > tol and float(np.mean(fold_diffs)) < -tol

        if broken:
            w_bp = median_L / B
            if B == 4:
                return f"w* -> L (breaks at B=4, w={w_bp:.1f} bp)"
            w_prev = median_L / prev_B
            return f"{w_bp:.1f} bp ({w_bp:.1f}--{w_prev:.1f} bp, B={B})"

    return f"< {median_L / eval_bins[-1]:.1f} bp"


def compute_length_dispersion_correlation(
    sequences: np.ndarray,
    species: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    k: int = 7,
) -> Tuple[float, float, int]:
    """
    Correlate within-species relative length dispersion MAD(L)/median(L) against
    median within-species shift inflation Delta D_{k,64} across fold-species groups.
    """
    dispersions, delta_medians = [], []
    mat_B1 = build_binned_sparse_matrix(sequences.tolist(), k=k, B=1)
    mat_B64 = build_binned_sparse_matrix(sequences.tolist(), k=k, B=64)

    for _, r_idx in folds:
        r_sp = species[r_idx]
        sp_to_r = defaultdict(list)
        for local_i, global_i in enumerate(r_idx):
            sp_to_r[r_sp[local_i]].append(global_i)

        for idxs in sp_to_r.values():
            if len(idxs) < 3:
                continue
            idxs_arr = np.array(idxs, dtype=int)
            lengths = np.array([len(sequences[i]) for i in idxs_arr], dtype=float)
            med_len = np.median(lengths)
            mad_len = np.median(np.abs(lengths - med_len))
            disp = mad_len / med_len if med_len > 0 else 0.0

            d1 = cosine_distance_matrix(mat_B1[idxs_arr], mat_B1[idxs_arr])
            d64 = cosine_distance_matrix(mat_B64[idxs_arr], mat_B64[idxs_arr])
            triu = np.triu_indices(len(idxs_arr), k=1)

            dispersions.append(disp)
            delta_medians.append(float(np.median(d64[triu]) - np.median(d1[triu])))

    if len(dispersions) < 2 or np.allclose(dispersions, dispersions[0]):
        return float("nan"), float("nan"), len(dispersions)
    rho, pval = spearmanr(dispersions, delta_medians)
    return float(rho), float(pval), len(dispersions)