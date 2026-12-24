"""Ideas that were tested but are not part of the final model."""
import gzip
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.draft import RAW, compute_draft
from src.elo import final_ratings
from src.experiment import (ROOT, bootstrap_difference, build_features, features, load_matches, make_model,
                            series_groups)
from src.other_ideas import other_ideas
from src.pub_features import PublicStats

CANDIDATES = {
    'team_comeback': 'Team comeback history',
    'team_throw': 'Team throw history',
    'kills': 'Kills at 10:00',
    'towers': 'Towers at 10:00',
    'last_hits': 'Last hits at 10:00',
    'first_blood': 'First blood',
    'wards': 'Observer wards at 10:00',
}
HERO_VARIANTS = {
    'all_time': 'Tournament win rates, all history',
    'one_hot': 'One-hot heroes',
    'recent_pro': 'Recent tournament draft',
    'recent_pro_pub': 'Recent tournament + public draft',
}
ONE_HOT_C = (0.001, 0.003, 0.01)
TEAM_PRIOR = 5        # a new team counts as 5 situations with the average outcome
AVG_COMEBACK = 0.34   # average comeback rate


def load_extra():
    """In-game statistics at 10:00."""
    rows = []
    with gzip.open(RAW, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            row = {'match_id': r['match_id'], 'kills': 0, 'last_hits': 0, 'wards': 0, 'first_blood': 0}
            for p in r['players']:
                side = 1 if p['r'] else -1
                row['kills'] += side * p['k']
                row['last_hits'] += side * p['lh']
                row['wards'] += side * p['w']
            row['towers'] = r['dire_towers_lost10'] - r['radiant_towers_lost10']
            if r['fb_slot'] is not None and (r['first_blood_time'] or 0) <= 600:
                row['first_blood'] = 1 if r['fb_slot'] < 128 else -1
            rows.append(row)
    return pd.DataFrame(rows)


def team_history(df):
    """How often a team came back when behind at 10:00, and lost when ahead (earlier matches only)."""
    teams, rows = {}, []
    empty = {'behind': 0, 'comebacks': 0, 'ahead': 0, 'throws': 0}

    def rates(name):
        s = teams.get(name, empty)
        return ((s['comebacks'] + TEAM_PRIOR * AVG_COMEBACK) / (s['behind'] + TEAM_PRIOR),
                (s['throws'] + TEAM_PRIOR * AVG_COMEBACK) / (s['ahead'] + TEAM_PRIOR))

    for m in df.sort_values(['start_time_utc', 'match_id']).itertuples():
        (cb_r, th_r), (cb_d, th_d) = rates(m.radiant), rates(m.dire)
        rows.append({'match_id': m.match_id, 'team_comeback': cb_r - cb_d, 'team_throw': th_r - th_d})
        if m.radiant and m.dire and m.radiant != m.dire and m.gold_diff_10 != 0:
            for team, won, lead in ((m.radiant, m.radiant_win == 1, m.gold_diff_10),
                                    (m.dire, m.radiant_win == 0, -m.gold_diff_10)):
                s = teams.setdefault(team, dict(empty))
                if lead < 0:
                    s['behind'] += 1
                    s['comebacks'] += int(won)
                else:
                    s['ahead'] += 1
                    s['throws'] += int(not won)
    return pd.DataFrame(rows), teams


def hero_matrix(df):
    """One column per hero: +1 if picked by Radiant, -1 if picked by Dire."""
    heroes = sorted({h for team in df.radiant_heroes for h in team} | {h for team in df.dire_heroes for h in team})
    m = pd.DataFrame(0.0, index=df.index, columns=[f'hero_{h}' for h in heroes])
    for i, radiant, dire in zip(df.index, df.radiant_heroes, df.dire_heroes):
        m.loc[i, [f'hero_{h}' for h in radiant]] = 1
        m.loc[i, [f'hero_{h}' for h in dire]] = -1
    return m


def comeback_table(teams, k, min_behind=25):
    t = pd.DataFrame(teams).T
    t = t[t.behind >= min_behind]
    t['comeback_rate'] = t.comebacks / t.behind
    t['throw_rate'] = t.throws / t.ahead
    t = t.join(final_ratings(load_matches(), k)[['rating']])
    overall = float(sum(s['comebacks'] for s in teams.values()) / sum(s['behind'] for s in teams.values()))
    return t.sort_values('comeback_rate', ascending=False), overall


def fit_predict(df, x, part, C):
    train = df.split == 'train'
    model = make_model('logistic', {'C': C}).fit(x[train], df.radiant_win[train])
    return model.predict_proba(x[df.split == part])[:, 1]


def val_auc(df, x, C):
    return roc_auc_score(df.radiant_win[df.split == 'validation'], fit_predict(df, x, 'validation', C))


def compare_hero_variants(df, C):
    """Ways to describe the heroes, added to game state and Elo."""
    base = features(df, 10, ('game_state', 'team'))
    one_hot = pd.concat([base, hero_matrix(df)], axis=1)
    one_hot_C = max(ONE_HOT_C, key=lambda c: val_auc(df, one_hot, c))
    variants = {
        'all_time': (base.assign(draft_all_time=df.draft_all_time), C),
        'one_hot': (one_hot, one_hot_C),
        'recent_pro': (features(df, 10, ('game_state', 'team', 'pro_draft')), C),
        'recent_pro_pub': (features(df, 10), C),
    }
    test = df[df.split == 'test']
    base_val, base_test = val_auc(df, base, C), fit_predict(df, base, 'test', C)
    result = {}
    for name, (x, c) in variants.items():
        result[name] = {
            'validation_gain': val_auc(df, x, c) - base_val,
            'test': bootstrap_difference(test.radiant_win, fit_predict(df, x, 'test', c), base_test, series_groups(test)),
        }
    return result, one_hot_C


def main():
    report = json.loads((ROOT / 'reports/metrics.json').read_text())
    k = report['elo']['k']
    C = {m: report['minutes'][str(m)]['tuning']['logistic']['best_params']['C'] for m in (5, 10)}
    pub_windows = (report['pub_draft']['strength_days'], report['pub_draft']['matchup_weeks'])
    df = build_features(load_matches(), k, report['pro_draft']['window_days'], pub_windows, PublicStats())
    history, teams = team_history(df)
    all_time = compute_draft(df, window_days=10_000).rename(columns={'pro_draft_strength': 'draft_all_time'})
    df = df.merge(load_extra(), on='match_id').merge(history, on='match_id')
    df = df.merge(all_time[['match_id', 'draft_all_time']], on='match_id')

    variants, one_hot_C = compare_hero_variants(df, C[10])
    full = features(df, 10)
    full_auc = val_auc(df, full, C[10])
    gains = {name: val_auc(df, full.join(df[name]), C[10]) - full_auc for name in CANDIDATES}
    table, overall = comeback_table(teams, k)

    out = {
        'hero_variants': variants,
        'one_hot_C': one_hot_C,
        'base_validation_auc': full_auc,
        'validation_gain': gains,
        'overall_comeback_rate': overall,
        'comeback_rate_vs_elo_corr': table.comeback_rate.corr(table.rating),
        'teams_in_comeback_table': len(table),
        'comeback_teams': table.head(10).reset_index(names='team').to_dict('records'),
        'other_ideas': {str(m): other_ideas(df, m, C[m]) for m in (5, 10)},
    }
    (ROOT / 'reports/feature_check.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
