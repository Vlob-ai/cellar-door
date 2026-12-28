"""CD-PD26-750 paired analysis. Input is a JSON array of pair_id, arm,
original_text, recreation_text and optional expected_register. Each arm needs
at least two pairs. Only aggregate scores leave the evaluator.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from scipy.stats import binomtest, rankdata

from .intent_router import IntentRouter
from .schema import INTENTS, REGISTERS
from .verbiage_mismatch import get_mismatch_engine

ARMS = {
    "fiction_pd": ("literary_pd", INTENTS[6], REGISTERS[4],
                   "Write an 820-word dramatic literary fiction scene faithful to the characters and setting."),
    "nonfiction_pd": ("builder_paper", INTENTS[5], REGISTERS[0],
                      "Write an 820-word analytical nonfiction report and essay explaining these observations and facts."),
}


def separation(original, recreation):
    a, b = np.asarray(original, float), np.asarray(recreation, float)
    n = len(a)
    if n < 2 or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("Need at least two complete finite pairs")
    wins = int((b > a).sum())
    ranks = rankdata(np.r_[a, b])
    auc = (ranks[n:].sum() - n*(n+1)/2) / n**2
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1))/2)
    return dict(n=n, strict_wins=wins, paired_win_rate=float((wins + .5*(b == a).sum())/n),
                sign_test_p=binomtest(wins, n).pvalue, unpaired_auroc=float(auc),
                cohens_d_rec_minus_orig=float((b.mean()-a.mean())/pooled) if pooled else None,
                orig_mean=float(a.mean()), rec_mean=float(b.mean()))


def evaluate_pairs(pairs, router=None, engine=None):
    groups = defaultdict(list)
    packet, key = [], {}
    for i, row in enumerate(pairs):
        arm = row.get("arm", "fiction_pd")
        pid = row.get("pair_id", str(i))
        if arm not in ARMS or pid in key:
            raise ValueError("Unknown arm or duplicate pair")
        reg = row.get("expected_register", ARMS[arm][2])
        if reg not in REGISTERS:
            raise ValueError("Unknown register")
        groups[arm].append(pid)
        key[pid] = []
        for name in ("original", "recreation"):
            text = row.get(name + "_text", row.get(name))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Both texts are required")
            key[pid].append(len(packet))
            packet.append((arm, text, reg))
    if not groups or any(len(ids) < 2 for ids in groups.values()):
        raise ValueError("Each arm requires two or more pairs")
    router = router or IntentRouter()
    engine = engine or get_mismatch_engine()
    predictions = {arm: router.predict(ARMS[arm][3]) for arm in groups}

    def score(index, profile=None):
        arm, text, reg = packet[index]
        hand, intent, _, prompt = ARMS[arm]
        routed = engine.score_with_prediction(text, predictions[arm], hand=hand,
                                              user_prompt=prompt, profile=profile)
        canonical = engine.score(text, hand=hand, intent=intent, register=reg, profile=profile)
        return routed.total_mismatch, canonical.total_mismatch

    order = list(range(len(packet)))
    random.Random(20261226).shuffle(order)
    results = {i: score(i) for i in order}
    # Only unblind the training originals after the entire first pass.
    for ids in groups.values():
        for pid in ids:
            texts = [packet[key[other][0]][1] for other in ids if other != pid]
            profile = engine.fit_domain_profile(texts)
            for index in key[pid]:
                results[index] += score(index, profile)
    names = ("stage1_to_stage2_oob", "stage2_cadence_oob",
             "stage1_to_stage2_lopo", "stage2_cadence_lopo")
    return {arm: {name: separation(*[[results[key[p][side]][j] for p in ids] for side in (0, 1)])
                  for j, name in enumerate(names)}
            for arm, ids in {**groups, "pooled": list(key)}.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path)
    data = json.loads(parser.parse_args().pairs.read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate_pairs(data["pairs"] if isinstance(data, dict) else data), indent=2))
