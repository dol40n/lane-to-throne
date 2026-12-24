"""The model in gold equivalents, and two common beliefs of players checked on the data."""
import json

import joblib
import numpy as np
import pandas as pd

from src.experiment import GROUPS, ROOT, SEED, build_features, features, load_matches, series_groups
from src.pub_features import PublicStats

LEAD_BINS = (0, 1000, 2000, 3000, 4000, 5000, 7000)
ELO_GAP = 100
DRAFT_TEMPO = 500      # draft usually ahead / behind at 10:00 by more than this
BOOTSTRAPS = 2000


def lead_table(df, minute=10):
    """How often the team ahead in gold at `minute` wins, by size of the lead."""
    gold = df[f'gold_diff_{minute:02}']
    leader_won = np.where(gold > 0, df.radiant_win, 1 - df.radiant_win)
    t = pd.DataFrame({'lead': gold.abs(), 'won': leader_won})[gold != 0]
    t['bin'] = pd.cut(t.lead, list(LEAD_BINS) + [np.inf], right=False)
    rows = t.groupby('bin', observed=True).won.agg(['mean', 'size'])
    return [{'from': int(b.left), 'to': None if np.isinf(b.right) else int(b.right),
             'leader_win_rate': float(r['mean']), 'n': int(r['size'])} for b, r in rows.iterrows()]


def gold_equivalents(final, sample):
    """Raw logistic coefficients divided by the gold coefficient: 'one unit of X is worth N gold'."""
    scaler, regression = final.model
    columns = list(features(sample, 10).columns)
    raw = regression.coef_[0] / scaler.scale_
    per_unit = dict(zip(columns, raw / raw[0]))
    intercept = regression.intercept_[0] - raw @ scaler.mean_
    draft = [c for c in columns if c in GROUPS['pro_draft'] + GROUPS['pub_draft'] and c != 'pro_draft_gold10']
    draft_gold = features(sample, 10)[draft].to_numpy() @ np.array([per_unit[c] for c in draft])
    return {'per_unit': {c: float(v) for c, v in per_unit.items()},
            'elo_100': float(100 * per_unit['elo_diff']),
            'radiant_side': float(intercept / raw[0]),
            'typical_draft_edge': float(np.std(draft_gold))}


def rate_gap(won, a, b, groups):
    """Mean of `won` in group a minus group b, with a 95% cluster-bootstrap interval over series."""
    won, a, b = np.asarray(won, float), np.asarray(a), np.asarray(b)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(BOOTSTRAPS):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        gaps.append(won[rows][a[rows]].mean() - won[rows][b[rows]].mean())
    low, high = np.quantile(gaps, [.025, .975])
    return {'a': float(won[a].mean()), 'n_a': int(a.sum()), 'b': float(won[b].mean()), 'n_b': int(b.sum()),
            'gap': float(won[a].mean() - won[b].mean()), 'ci_95': [float(low), float(high)]}


def heuristics(df):
    """Late-game drafts holding a lead, and strong teams coming back."""
    gold = df.gold_diff_10.to_numpy()
    side = np.sign(gold)
    leader_won = np.where(gold > 0, df.radiant_win, 1 - df.radiant_win)
    groups = series_groups(df)
    # the leader's draft usually trails (late) or leads (early) at 10:00
    lead = np.abs(gold)
    moderate = (lead >= 1000) & (lead < 4000)
    expected = df.pro_draft_gold10.to_numpy() * side
    tempo = rate_gap(leader_won, moderate & (expected < -DRAFT_TEMPO), moderate & (expected > DRAFT_TEMPO), groups)
    tempo['mean_lead'] = {'late': float(lead[moderate & (expected < -DRAFT_TEMPO)].mean()),
                          'early': float(lead[moderate & (expected > DRAFT_TEMPO)].mean())}
    trailer_edge = -df.elo_diff.to_numpy() * side
    comeback = 1 - leader_won
    behind = rate_gap(comeback, (gold != 0) & (trailer_edge >= ELO_GAP), (gold != 0) & (trailer_edge <= -ELO_GAP), groups)
    behind['overall'] = float(comeback[gold != 0].mean())
    return {'late_draft_vs_early_draft': tempo, 'stronger_trailer_vs_weaker_trailer': behind}


def main():
    report = json.loads((ROOT / 'reports/metrics.json').read_text())
    df = build_features(load_matches(), report['elo']['k'], report['pro_draft']['window_days'],
                        (report['pub_draft']['strength_days'], report['pub_draft']['matchup_weeks']), PublicStats())
    view = {'matches': len(df),
            'radiant_win_rate': float(df.radiant_win.mean()),
            'lead_10': lead_table(df, 10),
            'lead_5': lead_table(df, 5),
            'gold_equivalents_10': gold_equivalents(joblib.load(ROOT / 'reports/model_10.joblib'), df),
            'heuristics': heuristics(df),
            'settings': {'elo_gap': ELO_GAP, 'draft_tempo_gold': DRAFT_TEMPO, 'moderate_lead': [1000, 4000],
                         'bootstraps': BOOTSTRAPS}}
    (ROOT / 'reports/player_view.json').write_text(json.dumps(view, indent=2))
    g, h = view['gold_equivalents_10'], view['heuristics']
    print(f"100 Elo = {g['elo_100']:.0f} gold; 1 XP = {g['per_unit']['xp_diff']:.2f} gold; Radiant side = {g['radiant_side']:+.0f} gold")
    for name, r in h.items():
        print(f"{name}: {r['a']:.3f} (n={r['n_a']}) vs {r['b']:.3f} (n={r['n_b']}), gap {r['gap']:+.3f} CI {np.round(r['ci_95'], 3)}")


if __name__ == '__main__':
    main()
