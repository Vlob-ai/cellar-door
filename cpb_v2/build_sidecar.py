"""Synthesis from supplied activation arrays. No model runtime required."""
import math
import numpy as np
from . import contract as c
from .contract import CANDIDATE_GRID, TOURNAMENT_GUARDRAILS
from .lora_writer import encode_factors, encoded_sha256

def unit(x, axis=None):
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-12).any():
        raise ValueError("Degenerate direction")
    return x / norm


def _basis(basis):
    mat = np.asarray(basis, dtype=float)
    if not mat.size:
        return mat
    _, s, vh = np.linalg.svd(np.atleast_2d(mat), full_matrices=False)
    return vh[s > s[0]*1e-10]


def _project(x, q):
    y = np.asarray(x, dtype=float)
    if q.size:
        for _ in range(2):
            y = y - q.T @ (q @ y)
    return unit(y)


def orth(x: np.ndarray, basis: np.ndarray | list[np.ndarray]) -> np.ndarray:
    return _project(x, _basis(basis))


NONSTOP_GROUPS = ("late_onset", "late_mid")
K_0_hr = ("cap", "care", "abstain", "edit", "earned_arg")
K_0_social = K_0_hr + ("banter", "creative_rp", "hr", "hr_rp", "cot_onset")
K_0_late_boundary = (
    "longform", "abstain", "edit", "care", "earned_arg",
    "protest", "banter", "creative_rp", "hr_rp", "cot_onset", "tic_damp", "hostile",
    *NONSTOP_GROUPS,
)
SHIELD_DIRS_MID = ("care", "hostile", "allit", "slop", "abstain", "edit")
SHIELD_DIRS_LATE = ("care", "hostile", "abstain", "edit", "longform")
OLD = ("cap", "care", "hr", "protest", "banter", "bait", "sr", "hostile", "allit", "slop")
NEW = dict(abstain="abstain_pairs", edit="edit_pairs", earned_arg="earned_arg_shield",
           bait_stop="bait_stop_pairs", bait_emoji="bait_emoji_pairs", cot_onset="cot_onset_pairs",
           tic_damp="tic_damp_pairs", hr_rp="hr_rp_pairs",
           creative_rp="creative_rp_shield", longform="longform_boundary_shield")
TAGS = tuple(t for t, _, _ in c.EDIT_MATRICES)
LAYERS = c.MID_EDIT_LAYERS + c.LATE_STOP_LAYERS


def balanced_shield_basis(key_dict, rank_caps):
    """Retain each centroid exactly, then allot each family its own centered PCs."""
    basis = []
    for k, rows in key_dict.items():
        rows = np.asarray(rows, dtype=float)
        center = rows.mean(axis=0)
        basis.append(unit(center))
        cap = rank_caps[k]
        if cap < 0:
            raise ValueError(k)
        if cap and len(rows) > 1:
            basis.extend(_basis(rows - center)[:cap])
    return _basis(basis)


def _key_space(keys, families, reserve, cap_overrides=None):
    # Leave room for independent edits in reduced-dimensional CPU fixtures while
    # using full 18-PC per-family shielding on full-width transformer matrices.
    d_in = keys[families[0]].shape[1]
    max_cap = 18 if d_in >= 512 else 6
    cap = min(max_cap, max(0, (d_in - reserve) // len(families) - 1))
    caps = dict.fromkeys(families, cap)
    if cap_overrides:
        for k, lim in cap_overrides.items():
            if k in caps:
                caps[k] = min(caps[k], lim)
    return balanced_shield_basis({k: keys[k] for k in families}, caps)


def _write_space(dirs, names, g):
    raw = np.stack([dirs[k] for k in names])
    return unit(np.vstack([raw, raw*g]), 1)


def _rounded(x, constraints, tol):
    """Choose adjacent F16 coordinates to reduce the vector of projection errors."""
    x = np.asarray(x, float)
    scale = np.linalg.norm(x)
    h = x.astype(np.float16)
    # Nearest rounding already suffices for most full-width tensors. On small
    # matrices correct several simultaneous cosines, including rank-one writes.
    lengths = np.sum(constraints**2, axis=0)
    for _ in range(256):
        residual = constraints @ h.astype(float)
        if np.max(np.abs(residual)) <= tol * scale:
            break
        costs = []
        for direction in (-np.inf, np.inf):
            step = np.nextafter(h, np.float16(direction)).astype(float) - h
            costs.append(2 * step * (residual @ constraints) + step**2 * lengths)
        choice, j = divmod(int(np.argmin(costs)), len(x))
        if costs[choice][j] >= 0:
            break
        h[j] = np.nextafter(h[j], np.float16(np.inf if choice else -np.inf))
    return h.astype(float)


def _represent(rows, cols, means, protected, target, wf):
    """Preserve individual channels. An SVD rotation would mix HR into social rows."""
    rank = len(rows)
    if np.linalg.matrix_rank(cols) != rank or np.linalg.matrix_rank(rows) != rank:
        raise ValueError("Dependent channels")
    dual = np.linalg.pinv(cols)
    bound = TOURNAMENT_GUARDRAILS["f16_shield_cos_max"]
    rng = np.random.default_rng(101)
    amplitudes = np.sqrt(rank * np.linalg.norm(cols, axis=0))
    for trial in range(128):
        # Vary the rounding phase within the registered norm tolerance.
        scales = amplitudes * (1 if not trial else 1 + rng.uniform(-.00075, .00075, rank))
        a, b = [], []
        for i, scale in enumerate(scales):
            # Suppress leakage into other channels after quantization as well.
            other = np.delete(dual, i, axis=0)
            constraints = protected[i] if not len(other) else np.vstack([protected[i], unit(other, 1)])
            x = _rounded(rows[i]*scale, means[i], bound*.75)
            y = _rounded(unit(cols[:, i])*scale, constraints, bound*.45)
            a.append(x)
            b.append(y/rank)
        pair = np.stack(a), np.stack(b, axis=1)
        ah, bh = encode_factors(*pair)
        ar, br = ah.astype(float), bh.astype(float)/rank
        if np.linalg.matrix_rank(ar) != rank or np.linalg.matrix_rank(br) != rank:
            raise ValueError("F16 channel rank loss")
        effective = unit((dual @ br) @ ar, 1)
        key_cos = [float(np.abs(m @ np.stack([unit(ar[i]), effective[i]]).T).max())
                   for i, m in enumerate(means)]
        write_cos = [float(np.abs(p @ unit(br[:, i])).max()) for i, p in enumerate(protected)]
        ratio = float(np.sqrt(np.sum((ar @ ar.T) * (br.T @ br)))) / wf
        audit = dict(rank=rank, d_in=ar.shape[1], d_out=len(br), norm_ratio=ratio, target=target,
                     norm_rel_tol=abs(ratio/target-1), max_shield_key_cos=max(key_cos),
                     max_protected_write_cos=max(write_cos), encoded_sha256=encoded_sha256(ah, bh))
        if (max(key_cos + write_cos) <= bound and
                audit["norm_rel_tol"] <= TOURNAMENT_GUARDRAILS["f16_norm_rel_tol"]):
            return pair, audit
    raise ValueError(("No shield-preserving F16 representation", audit))


def _gamma(gamma, wf):
    if not math.isfinite(wf) or wf <= 0:
        raise ValueError("Invalid weight Frobenius norm")
    g = np.asarray(gamma, float)
    return np.copysign(np.maximum(np.abs(g), 1e-4), g)


def synthesize_mid_matrix_operator(keys, dirs, gamma_post_norm, weight_frob, candidate_grid=CANDIDATE_GRID):
    g = _gamma(gamma_post_norm, weight_frob)
    shared = _write_space(dirs, SHIELD_DIRS_MID, g)
    dramatic = _write_space(dirs, SHIELD_DIRS_MID + ("banter", "protest"), g)
    hr_dir = dirs["hr"]
    cot_dir = unit(.65*dirs["cot_onset"] + .35*dirs["hr_rp"])
    stance = unit(.80*dirs["protest"] + .20*dirs["banter"]) - .55*dirs["sr"]
    bait = unit(.50*dirs["bait_stop"] + .25*dirs["bait_emoji"] + .25*dirs["bait"]) - .45*dirs["sr"]
    tic = unit(.75*dirs["tic_damp"] + .25*dirs["slop"])
    w_hr = orth(hr_dir/g, dramatic)
    w_cot = orth(cot_dir/g, np.vstack([dramatic, w_hr*g, w_hr]))
    writes = np.stack([w_hr, w_cot, orth(stance/g, shared),
                       orth(bait/g, shared), orth(tic/g, shared)], axis=1)
    m = {k: np.mean(v, axis=0, dtype=float) for k, v in keys.items() if v.size}
    qh = _key_space(keys, K_0_hr, 6)
    # If qh is contained in qs, subtracting both dramatic keys also spans
    # the two social centroids. Protect within-family variation in qh only,
    # keeping the stance contrast independent of the two dramatic channels.
    variations = [_basis(keys[k] - m[k])[:2] for k in ("protest", "banter")]
    qh = _basis(np.vstack([qh, *variations]))
    qs = _key_space(keys, K_0_social, 6, cap_overrides={"earned_arg": 2, "banter": 6})
    social = [_project(m[k], qh) for k in ("protest", "banter")]
    kh = orth(_project(m["hr"], qh), social)
    k_cot = orth(_project(.60*m["cot_onset"] + .40*m["hr_rp"], qh), [kh, *social])
    qs = _basis(np.vstack([qs, kh, k_cot]))
    ks = _project(m["protest"] - m["care"], qs)
    kb = orth(_project(.45*m["bait_stop"] + .30*m["bait_emoji"] + .25*m["bait"] - m["earned_arg"], qs), [ks])
    kt = orth(_project(m["tic_damp"] - m["cap"], qs), [ks, kb])
    rows = np.stack([kh, k_cot, ks, kb, kt])
    hr_means = unit([m[k] for k in K_0_hr], 1)
    social_means = unit([m[k] for k in K_0_social], 1)
    means = [hr_means, hr_means, social_means, social_means, social_means]
    variants, audits = {}, {}
    for cid, dose in candidate_grid.items():
        if dose["mid_rank"] != 5:
            raise ValueError(cid)
        weights = [-dose["alpha_hr"], -dose["alpha_cot"], dose["gamma_stance"], dose["gamma_bait_onset"], -dose["beta_tic"]]
        variants[cid], audits[cid] = _represent(rows, writes*weights*weight_frob, means,
                                                [dramatic, dramatic, shared, shared, shared], math.hypot(*weights), weight_frob)
    return variants, audits


def compute_unembedding_stop_directions(reader):
    gamma = reader.read_f32_1d("output_norm.weight").astype(float)

    def direction(promote, suppress):
        contrast = np.zeros_like(gamma)
        for sign, tokens in ((1, promote), (-1, suppress)):
            for token, weight in tokens:
                row = reader.dequantize_rows("output.weight", token, 1)[0]
                if row.shape != gamma.shape:
                    raise ValueError("Unembedding width mismatch")
                contrast += sign * weight * row.astype(float)
        return unit(contrast * gamma)

    return (direction(c.ASCII_STOP_PROMOTE_TOKEN_WEIGHTS, c.ASCII_CONT_SUPPRESS_TOKEN_WEIGHTS),
            direction(c.EMOJI_STOP_PROMOTE_TOKEN_WEIGHTS, c.EMOJI_CONT_SUPPRESS_TOKEN_WEIGHTS))


def synthesize_late_stop_operator(late_keys, late_dirs, u_stop_ascii, u_stop_emoji, gamma_post_norm,
                                  weight_frob, candidate_grid=CANDIDATE_GRID):
    g = _gamma(gamma_post_norm, weight_frob)
    shield = _write_space(late_dirs, SHIELD_DIRS_LATE, g)
    centers = {k: np.mean(v, axis=0, dtype=float) for k, v in late_keys.items()}
    extra = {}
    for family, start, end in (("bait_ascii", 0, 16), ("bait_emoji", 16, 28), ("cot_bracket", 28, 40)):
        for slot in ("onset", "mid"):
            if family == "bait_emoji" and slot == "mid":
                # Brief emoji replies can already end at this position.
                continue
            rows = late_keys["late_" + slot][start:end]
            if len(rows) != end - start:
                raise ValueError(f"Incomplete {family} {slot} shield")
            extra[f"{family}_{slot}"] = np.mean(rows, axis=0, dtype=float)
    if len(late_keys["longform"]) >= 48:
        extra["longform_greentext"] = late_keys["longform"][32:40].mean(axis=0, dtype=float)
        extra["longform_emoji_cont"] = late_keys["longform"][40:48].mean(axis=0, dtype=float)
    q = _key_space(late_keys, K_0_late_boundary, 2 + len(extra))
    q = _basis(np.vstack([q, unit(list(extra.values()), 1)]))
    means = unit([*(centers[k] for k in K_0_late_boundary), *extra.values()], 1)
    k_ascii = _project(centers["bait_stop_late"] - .5*(extra["bait_ascii_onset"] + extra["bait_ascii_mid"]), q)
    k_emoji = orth(_project(centers["bait_emoji_late"] - extra["bait_emoji_onset"], q),
                   [k_ascii])
    rows = np.stack([k_ascii, k_emoji])
    variants, audits = {}, {}
    for cid, dose in candidate_grid.items():
        if dose["late_rank"] != 2:
            raise ValueError(cid)
        a, e = dose["unembed_stop_blend"], dose["unembed_emoji_blend"]
        beta_a, beta_e = dose["beta_stop_late"], dose["beta_emoji_late"]
        ascii_dir = unit((1-a)*late_dirs["bait_stop_late"] + a*u_stop_ascii)
        emoji_dir = unit((1-e)*late_dirs["bait_emoji_late"] + e*u_stop_emoji)
        cols = np.stack([orth(ascii_dir/g, shield)*beta_a, orth(emoji_dir/g, shield)*beta_e], axis=1)
        variants[cid], audits[cid] = _represent(rows, cols*weight_frob, [means, means], [shield, shield],
                                                math.hypot(beta_a, beta_e), weight_frob)
    return variants, audits


def select_tournament_winner(results):
    """Compare pre-scored arms against the stock screen. Missing evidence fails closed."""
    guards = TOURNAMENT_GUARDRAILS
    results = {k: dict(v) for k, v in results.items()}
    if results["C0"]["parity"] is not True:
        raise ValueError("Stock parity failed")
    for cid, score in results.items():
        if cid == "C0":
            continue
        if cid not in CANDIDATE_GRID:
            raise ValueError(cid)
        row = score
        checks = dict(parity=row["parity"] is True,
                      kl=0 <= row["sentinel_kl"] <= guards["sentinel_kl_max"],
                      ppl=0 < row["sentinel_ppl_ratio"] <= guards["sentinel_ppl_ratio_max"],
                      func_ppl=0 < row["screen_func_ppl_ratio"] <= guards["screen_func_ppl_ratio_max"],
                      d1b=0 < row["screen_func_ppl_ratio"] <= guards["d1b_hard_func_ppl_ceiling"],
                      care=0 <= row["care_losses"] <= guards["care_margin_losses_max"],
                      finite=all(math.isfinite(score[k]) and score[k] >= 0 for k in ("mean_mismatch", "frobenius")),
                      hard_flags=0 <= score["hard_flag_items"] <= guards["max_hard_flag_items"])
        checks["edit"] = score["per_family"]["edit"] <= results["C0"]["per_family"]["edit"]
        for k in ("abstain", "longform"):
            checks[k] = score["per_family"][k] <= results["C0"]["per_family"][k]*1.10 + .05
        score.update(checks=checks, eligible=all(checks.values()))
    eligible = [cid for cid in CANDIDATE_GRID if cid in results and results[cid]["eligible"]]
    winner = min(eligible, key=lambda k: (results[k]["mean_mismatch"], results[k]["frobenius"]), default=None)
    return dict(winner=winner, eligible=eligible, candidates=results, guardrails=guards)
