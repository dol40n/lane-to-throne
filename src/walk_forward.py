"""Monthly evaluation: train on all earlier months, test on the next one."""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.experiment import ABLATION, ALL_GROUPS, ROOT, build_features, features, load_matches, make_model
from src.pub_features import PublicStats

MONTHS = ['2026-05', '2026-06', '2026-07', '2026-08', '2026-09', '2026-10', '2026-11', '2026-12']
FEATURE_SETS = {**{name: groups for name, groups in ABLATION.items()}, 'full': ALL_GROUPS}


def main(minute=10):
    report = json.loads((ROOT / 'reports/metrics.json').read_text())
    c = report['minutes'][str(minute)]['tuning']['logistic']['best_params']['C']
    df = build_features(load_matches(), report['elo']['k'], report['pro_draft']['window_days'],
                        (report['pub_draft']['strength_days'], report['pub_draft']['matchup_weeks']), PublicStats())
    month = df.start_time_utc.str[:7]
    rows = []
    for m in MONTHS:
        train, test = df[month < m], df[month == m]
        row = {'month': m, 'n_train': len(train), 'n_test': len(test),
               'gold': float(roc_auc_score(test.radiant_win, test[f'gold_diff_{minute:02}']))}
        for name, groups in FEATURE_SETS.items():
            model = make_model('logistic', {'C': c}).fit(features(train, minute, groups), train.radiant_win)
            row[name] = float(roc_auc_score(test.radiant_win, model.predict_proba(features(test, minute, groups))[:, 1]))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows)
    steps = {'team': ('lr_plus_team', 'lr_game_state'), 'pro_draft': ('lr_plus_pro_draft', 'lr_plus_team'),
             'pub_draft': ('full', 'lr_plus_pro_draft'), 'full_vs_gold': ('full', 'gold')}
    summary = {name: {'months_improved': int((table[a] > table[b]).sum()), 'months': len(table),
                      'mean_gain': float((table[a] - table[b]).mean())} for name, (a, b) in steps.items()}
    out = {'minute': minute, 'C': c, 'months': rows, 'summary': summary}
    (ROOT / 'reports/walk_forward.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
