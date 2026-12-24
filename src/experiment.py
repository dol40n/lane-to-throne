"""Tune, train and evaluate the models for minute 5 and minute 10."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.build_dataset import GOLD, XP
from src.draft import WINDOW_GRID, add_draft, add_heroes
from src.elo import add_elo
from src.pub_features import MATCHUP_WEEKS_GRID, STRENGTH_DAYS_GRID, PublicStats, add_pub

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'data/dota2_matches.csv'
SEED = 42
MINUTES = (5, 10)
K_GRID = (16, 24, 32, 48)
GRIDS = {
    'logistic': [{'C': c} for c in (0.01, 0.1, 1, 10)],
    'random_forest': [{'max_depth': d, 'min_samples_leaf': leaf} for d in (4, 8) for leaf in (20, 50)],
    'gradient_boosting': [{'learning_rate': lr, 'max_leaf_nodes': leaves} for lr in (0.03, 0.1) for leaves in (7, 15)],
}
BOOTSTRAPS = 2000

GROUPS = {
    'game_state': ['gold_diff', 'xp_diff'],
    'team': ['elo_diff'],
    'pro_draft': ['pro_draft_strength', 'pro_draft_gold10'],
    'pub_draft': ['pub_draft_strength', 'pub_counter', 'pub_synergy'],
}
ALL_GROUPS = tuple(GROUPS)
ABLATION = {
    'lr_game_state': ('game_state',),
    'lr_plus_team': ('game_state', 'team'),
    'lr_plus_pro_draft': ('game_state', 'team', 'pro_draft'),
}
NAMES = {
    'majority': 'Majority-class baseline',
    'gold': 'Gold-lead baseline',
    'lr_game_state': 'LR: game state',
    'lr_plus_team': 'LR: + team strength',
    'lr_plus_pro_draft': 'LR: + pro draft',
    'logistic': 'Logistic regression (all features)',
    'random_forest': 'Random forest (all features)',
    'gradient_boosting': 'Gradient boosting (all features)',
    'final': 'Final model (calibrated)',
}
FAMILIES = ('logistic', 'random_forest', 'gradient_boosting')


def load_matches(path=CSV):
    return pd.read_csv(path, keep_default_na=False)


def validate_dataset(df):
    """Raise if the splits overlap in time or share a series."""
    if df.empty or not df.match_id.is_unique:
        raise ValueError('Invalid or duplicate match IDs')
    if set(df.split) != {'train', 'validation', 'test'} or not set(df.radiant_win) <= {0, 1}:
        raise ValueError('Unexpected split names or class labels')
    for earlier, later in (('train', 'validation'), ('validation', 'test')):
        if df[df.split == earlier].start_time_utc.max() >= df[df.split == later].start_time_utc.min():
            raise ValueError('The time ranges of the splits overlap')
    known = df[df.series_id > 0]
    if (known.groupby('series_id').split.nunique() > 1).any():
        raise ValueError('A series spans different splits')
    if df[GOLD + XP].isna().any().any():
        raise ValueError('Incomplete minute snapshots')


def series_groups(df):
    """Series ID; a match without a known series is its own cluster."""
    return np.where(df.series_id > 0, df.series_id, -df.match_id)


def features(df, minute, groups=ALL_GROUPS):
    """Model input at the given minute."""
    columns = {
        'gold_diff': df[f'gold_diff_{minute:02}'],
        'xp_diff': df[f'xp_diff_{minute:02}'],
    }
    x = pd.DataFrame(columns, index=df.index)
    for name in sum((GROUPS[g] for g in groups), []):
        if name not in x:
            x[name] = df[name]
    return x[sum((GROUPS[g] for g in groups), [])].astype(float)


def make_model(family, params):
    if family == 'random_forest':
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **params)
    if family == 'gradient_boosting':
        return HistGradientBoostingClassifier(max_iter=300, l2_regularization=1.0, random_state=SEED, **params)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **params))


def _val_auc(df, columns_fn, params=None):
    """Validation ROC-AUC of a logistic regression (used to pick feature hyperparameters)."""
    train, val = df[df.split == 'train'], df[df.split == 'validation']
    model = make_model('logistic', params or {'C': 1}).fit(columns_fn(train), train.radiant_win)
    return float(roc_auc_score(val.radiant_win, model.predict_proba(columns_fn(val))[:, 1]))


def choose_k(df):
    table = {}
    for k in K_GRID:
        val = add_elo(df, k).query("split == 'validation'")
        table[k] = float(roc_auc_score(val.radiant_win, val.elo_diff))
    return max(table, key=table.get), table


def choose_window(df):
    table = {days: _val_auc(add_draft(df, days), lambda d: features(d, 10, ('game_state', 'team', 'pro_draft')))
             for days in WINDOW_GRID}
    return max(table, key=table.get), table


def choose_pub_windows(df, stats):
    table = {}
    for days in STRENGTH_DAYS_GRID:
        for weeks in MATCHUP_WEEKS_GRID:
            table[(days, weeks)] = _val_auc(add_pub(df, stats, days, weeks), lambda d: features(d, 10))
    return max(table, key=table.get), table


def build_features(raw, k, window, pub_windows, stats):
    df = add_draft(add_elo(add_heroes(raw), k), window)
    return add_pub(df, stats, *pub_windows)


def to_class(probabilities):
    return (np.asarray(probabilities) >= 0.5).astype(int)


def score(y, p, gold):
    """Classification metrics, and recall and precision for comebacks.

    A comeback is a win of the team that was behind in gold at the prediction minute.
    """
    y, p, gold = np.asarray(y), np.asarray(p), np.asarray(gold)
    pred = to_class(p)
    real_comeback = ((gold < 0) & (y == 1)) | ((gold > 0) & (y == 0))
    called_comeback = ((gold < 0) & (pred == 1)) | ((gold > 0) & (pred == 0))
    hit = int((real_comeback & called_comeback).sum())
    n_real, n_called = int(real_comeback.sum()), int(called_comeback.sum())
    return {
        'roc_auc': float(roc_auc_score(y, p)),
        'accuracy': float(accuracy_score(y, pred)),
        'f1_radiant': float(f1_score(y, pred, zero_division=0)),
        'log_loss': float(log_loss(y, p, labels=[0, 1])),
        'brier': float(brier_score_loss(y, p)),
        'comeback_n': n_real,
        'comeback_called': n_called,
        'comeback_detected': hit,
        'comeback_recall': hit / n_real if n_real else None,
        'comeback_precision': hit / n_called if n_called else None,
        'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def bootstrap_difference(y, p_a, p_b, groups, metric='roc_auc', repetitions=BOOTSTRAPS):
    """95% interval of metric(A) - metric(B).

    Games of one series are dependent, so whole series are resampled.
    """
    measure = roc_auc_score if metric == 'roc_auc' else (lambda yy, pp: accuracy_score(yy, to_class(pp)))
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(repetitions):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        differences.append(measure(y[rows], p_a[rows]) - measure(y[rows], p_b[rows]))
    low, high = np.quantile(differences, [0.025, 0.975])
    return {'delta': float(measure(y, p_a) - measure(y, p_b)), 'ci_95': [float(low), float(high)],
            'clusters': len(blocks), 'replicates': repetitions}


def calibration(y, p, bins=10):
    """Reliability curve and expected calibration error (ECE)."""
    observed, predicted = calibration_curve(y, p, n_bins=bins, strategy='quantile')
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, bins - 1)
    ece = sum(abs(np.mean(y[which == b]) - np.mean(p[which == b])) * np.mean(which == b)
              for b in range(bins) if np.any(which == b))
    return {'predicted': predicted.tolist(), 'observed': observed.tolist(), 'ece': float(ece)}


class TemperatureScaled:
    """Multiplies the log-odds of a fitted classifier by a constant chosen on validation."""

    def __init__(self, model, x_val, y_val):
        self.model = model
        z = self._logit(model.predict_proba(x_val)[:, 1])
        self.scale = float(LogisticRegression(fit_intercept=False, C=1e6).fit(z[:, None], y_val).coef_[0][0])

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict_proba(self, x):
        p = 1 / (1 + np.exp(-self.scale * self._logit(self.model.predict_proba(x)[:, 1])))
        return np.column_stack([1 - p, p])


def tune(family, x_train, y_train, x_val, y_val):
    best, trials = None, []
    for params in GRIDS[family]:
        model = make_model(family, params).fit(x_train, y_train)
        auc = roc_auc_score(y_val, model.predict_proba(x_val)[:, 1])
        trials.append({'params': params, 'roc_auc': float(auc)})
        if best is None or auc > best[0]:
            best = (auc, params, model)
    return best[2], {'best_params': best[1], 'validation_auc': float(best[0]), 'trials': trials}


def train_minute(df, minute):
    train, val, test = (df[df.split == s] for s in ('train', 'validation', 'test'))
    y_train, y_val, y_test = train.radiant_win, val.radiant_win, test.radiant_win
    gold_col = f'gold_diff_{minute:02}'

    majority = DummyClassifier(strategy='prior').fit(train[[gold_col]], y_train)
    # no intercept: equal gold must give p = 0.5
    gold_rule = LogisticRegression(fit_intercept=False).fit(train[[gold_col]] / 1000, y_train)

    variants = {name: ('logistic', groups) for name, groups in ABLATION.items()}
    variants.update({family: (family, ALL_GROUPS) for family in FAMILIES})
    models, tuning = {}, {}
    for name, (family, groups) in variants.items():
        models[name], tuning[name] = tune(family, features(train, minute, groups), y_train,
                                          features(val, minute, groups), y_val)
    selected = max(FAMILIES, key=lambda f: tuning[f]['validation_auc'])
    final = TemperatureScaled(models[selected], features(val, minute), y_val)

    p = {'majority': majority.predict_proba(test[[gold_col]])[:, 1],
         'gold': gold_rule.predict_proba(test[[gold_col]] / 1000)[:, 1]}
    for name, (_, groups) in variants.items():
        p[name] = models[name].predict_proba(features(test, minute, groups))[:, 1]
    p['final'] = final.predict_proba(features(test, minute))[:, 1]

    regression = models['logistic'][-1]
    result = {
        'minute': minute,
        'n_train': len(train), 'n_validation': len(val), 'n_test': len(test),
        'selected_model': selected,
        'temperature_scale': final.scale,
        'tuning': tuning,
        'test': {name: score(y_test, prob, test[gold_col]) for name, prob in p.items()},
        'logistic_standardized_coefficients': dict(zip(features(test, minute).columns, regression.coef_[0].tolist())),
        'calibration_before': calibration(y_test.to_numpy(), p[selected]),
        'calibration': calibration(y_test.to_numpy(), p['final']),
    }
    predictions = pd.DataFrame({'match_id': test.match_id.to_numpy(), 'minute': minute,
                                'radiant_win': y_test.to_numpy(), **{f'p_{n}': v for n, v in p.items()}})
    return result, predictions, final


def minute_curve(df):
    """Test ROC-AUC at every minute from 0 to 10, with C = 1."""
    train, test = df[df.split == 'train'], df[df.split == 'test']
    curve = []
    for minute in range(11):
        row = {'minute': minute, 'gold': float(roc_auc_score(test.radiant_win, test[f'gold_diff_{minute:02}']))}
        for name, groups in list(ABLATION.items())[1:] + [('full', ALL_GROUPS)]:
            model = make_model('logistic', {'C': 1}).fit(features(train, minute, groups), train.radiant_win)
            row[name] = float(roc_auc_score(test.radiant_win, model.predict_proba(features(test, minute, groups))[:, 1]))
        curve.append(row)
    return curve


def run(csv=CSV, out=ROOT / 'reports', repetitions=BOOTSTRAPS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_matches(csv)
    validate_dataset(raw)
    stats = PublicStats()

    k, k_table = choose_k(raw)
    with_elo = add_elo(add_heroes(raw), k)
    window, window_table = choose_window(with_elo)
    with_draft = add_draft(with_elo, window)
    pub_windows, pub_table = choose_pub_windows(with_draft, stats)
    df = add_pub(with_draft, stats, *pub_windows)
    print(f'Chosen on validation: Elo K = {k}, pro-draft window = {window} days, '
          f'public windows = {pub_windows[0]} days / {pub_windows[1]} weeks', flush=True)

    results, predictions = {}, {}
    for minute in MINUTES:
        print(f'Training: minute {minute}', flush=True)
        results[minute], predictions[minute], model = train_minute(df, minute)
        joblib.dump(model, out / f'model_{minute}.joblib', compress=3)

    test = df[df.split == 'test']
    y, groups = test.radiant_win.to_numpy(), series_groups(test)
    best = {m: predictions[m]['p_final'].to_numpy() for m in MINUTES}
    p5, p10 = predictions[5], predictions[10]

    def boot(a, b, metric='roc_auc'):
        return bootstrap_difference(y, a, b, groups, metric, repetitions)

    comparisons = {
        'model_vs_gold_10': boot(best[10], p10.p_gold),
        'model_vs_gold_10_accuracy': boot(best[10], p10.p_gold, 'accuracy'),
        'model_vs_gold_5': boot(best[5], p5.p_gold),
        'team_effect_10': boot(p10.p_lr_plus_team, p10.p_lr_game_state),
        'pro_draft_effect_10': boot(p10.p_lr_plus_pro_draft, p10.p_lr_plus_team),
        'pub_draft_effect_10': boot(p10.p_logistic, p10.p_lr_plus_pro_draft),
        'pub_draft_effect_5': boot(p5.p_logistic, p5.p_lr_plus_pro_draft),
        'minute10_vs_5': boot(best[10], best[5]),
    }
    report = {
        'seed': SEED,
        'elo': {'k': k, 'validation_auc_by_k': {str(key): v for key, v in k_table.items()}},
        'pro_draft': {'window_days': window, 'validation_auc_by_window': {str(key): v for key, v in window_table.items()}},
        'pub_draft': {'strength_days': pub_windows[0], 'matchup_weeks': pub_windows[1],
                      'validation_auc': {f'{d}d_{w}w': v for (d, w), v in pub_table.items()}},
        'minutes': {str(m): r for m, r in results.items()},
        'comparisons': comparisons,
        'minute_curve': minute_curve(df),
    }
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    pd.concat(predictions.values()).to_csv(out / 'test_predictions.csv', index=False, lineterminator='\n')

    for m in MINUTES:
        print(m, results[m]['selected_model'], 'scale', round(results[m]['temperature_scale'], 3),
              {n: round(r['roc_auc'], 4) for n, r in results[m]['test'].items()})
    for name, c in comparisons.items():
        print(name, round(c['delta'], 4), [round(v, 4) for v in c['ci_95']])
    return report


if __name__ == '__main__':
    # pickled models must refer to src.experiment, not __main__
    from src import experiment
    experiment.run()
