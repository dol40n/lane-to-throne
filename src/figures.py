"""Figures for the README and the notebook."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve

from src.experiment import NAMES, ROOT

BG, PANEL, GRID, TEXT, MUTED = '#0c0e12', '#141820', '#262c38', '#efe9dc', '#9d978a'
RADIANT, DIRE, GOLD, XP, STONE = '#5fbf6a', '#d4513b', '#e2ae45', '#6f9fe0', '#7d8494'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'figure.facecolor': BG, 'axes.facecolor': PANEL,
    'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': TEXT,
    'axes.edgecolor': GRID, 'axes.titleweight': 'bold', 'savefig.facecolor': BG,
    'legend.facecolor': PANEL, 'legend.edgecolor': GRID,
})
FEATURE_LABELS = {'gold_diff': 'Gold difference', 'xp_diff': 'XP difference', 'elo_diff': 'Elo difference',
                  'pro_draft_strength': 'Pro draft strength', 'pro_draft_gold10': 'Pro draft early gold',
                  'pub_draft_strength': 'Public draft strength', 'pub_counter': 'Counter score',
                  'pub_synergy': 'Synergy score'}


def save(fig, name):
    out = ROOT / 'reports/figures'
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.png', dpi=155, bbox_inches='tight', pad_inches=.25)
    plt.close(fig)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, alpha=.8)
    ax.set_axisbelow(True)


def dataset_timeline(data):
    fig, ax = plt.subplots(figsize=(8.9, 4.1), layout='constrained')
    monthly = pd.crosstab(data.start_time_utc.str[:7], data.split)[['train', 'validation', 'test']]
    monthly.plot.bar(stacked=True, color=[STONE, XP, GOLD], width=.72, ax=ax, rot=0)
    ax.set(title='Matches per month', ylabel='Matches', xlabel='2026, by start date (UTC)')
    ax.set_xticks(range(len(monthly)), monthly.index.str[5:])
    ax.legend(['Train', 'Validation', 'Test'], loc='upper right')
    grid(ax)
    save(fig, 'dataset_timeline')


def _curves(ax, table, x):
    ax.plot(x, table.gold, 'o-', color=GOLD, lw=2.4, label='Gold-lead baseline')
    ax.plot(x, table.lr_plus_team, 'o--', color=STONE, lw=1.6, ms=4, label='+ team strength (Elo)')
    ax.plot(x, table.lr_plus_pro_draft, 'o--', color=XP, lw=1.6, ms=4, label='+ pro draft')
    ax.plot(x, table.full, 'o-', color=RADIANT, lw=2.8, label='+ public draft (final model)')


def minute_curve(curve):
    c = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(9, 4.4), layout='constrained')
    _curves(ax, c, c.minute)
    ax.fill_between(c.minute, c.gold, c.full, color=RADIANT, alpha=.10)
    ax.annotate(f"before the horn\nalready {c.full[0]:.2f}", (0, c.full[0]), (0.6, .735),
                color=RADIANT, fontsize=10, arrowprops=dict(arrowstyle='->', color=RADIANT))
    ax.set(title='Test ROC-AUC by game minute', xlabel='Game minute', ylabel='ROC-AUC', ylim=(.48, .84), xticks=range(11))
    ax.set_xticklabels([f'{m}:00' for m in range(11)])
    ax.legend(loc='lower right')
    grid(ax)
    save(fig, 'minute_curve')


def model_comparison(metrics):
    order = ['gold', 'lr_game_state', 'lr_plus_team', 'lr_plus_pro_draft', 'final', 'random_forest', 'gradient_boosting']
    labels = ['Gold\nbaseline', 'LR:\ngame state', '+ team', '+ pro\ndraft', '+ public draft\n(final)',
              'Random\nforest', 'Gradient\nboosting']
    fig, ax = plt.subplots(figsize=(10.2, 4.1), layout='constrained')
    x = np.arange(len(order))
    for i, (minute, color) in enumerate((('5', STONE), ('10', GOLD))):
        auc = [metrics[minute]['test'][k]['roc_auc'] for k in order]
        offset = .32 * i - .16
        bars = ax.bar(x + offset, auc, width=.29, color=color, label='5:00' if minute == '5' else '10:00')
        bars[4].set_color(RADIANT if minute == '10' else '#3f7f47')
        for j, v in enumerate(auc):
            ax.text(j + offset, v + .005, f'{v:.3f}', ha='center', fontsize=8)
    ax.axvline(4.5, color=GRID, lw=1)
    ax.set(title='Test ROC-AUC: baselines, feature ablation and model families', ylabel='ROC-AUC', ylim=(.5, .85))
    ax.set_xticks(x, labels, fontsize=9)
    ax.legend(loc='upper left', ncols=2)
    grid(ax)
    save(fig, 'model_comparison')


def coefficients(metrics):
    coef = metrics['10']['logistic_standardized_coefficients']
    keys = list(coef)[::-1]
    values = [coef[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout='constrained')
    ax.barh([FEATURE_LABELS[k] for k in keys], values, color=[DIRE if v < 0 else RADIANT for v in values])
    for i, v in enumerate(values):
        ax.text(v + (.015 if v >= 0 else -.015), i, f'{v:+.2f}', va='center', ha='left' if v >= 0 else 'right')
    ax.axvline(0, color=MUTED, lw=1)
    ax.set(title='Model weights (minute 10)', xlabel='Logistic regression coefficient (standardised features)',
           xlim=(min(values) - .2, max(values) * 1.2))
    save(fig, 'coefficients')


def calibration(metrics):
    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout='constrained')
    ax.plot([0, 1], [0, 1], '--', color=MUTED, lw=1, label='Perfect calibration')
    for key, color, label in (('calibration_before', DIRE, 'before scaling'), ('calibration', RADIANT, 'after temperature scaling')):
        c = metrics['10'][key]
        ax.plot(c['predicted'], c['observed'], 'o-', color=color, lw=2, label=f"{label} (ECE {c['ece']:.3f})")
    ax.set(title='Calibration on the test set, minute 10', xlabel='Predicted P(Radiant wins)', ylabel='Observed Radiant win rate',
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc='upper left', fontsize=9)
    grid(ax, 'both')
    save(fig, 'calibration')


def walk_forward(wf):
    t = pd.DataFrame(wf['months'])
    fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
    _curves(ax, t, t.month.str[5:])
    for i, n in enumerate(t.n_test):
        ax.text(i, .675, f'n={n}', ha='center', fontsize=8, color=MUTED)
    ax.set(title='Walk-forward: train on all earlier months, test on the next one (minute 10)',
           xlabel='Test month (2026)', ylabel='ROC-AUC', ylim=(.66, .84))
    ax.legend(loc='upper left', ncols=2, fontsize=9)
    grid(ax)
    save(fig, 'walk_forward')


def hero_variants(check):
    names = ['Tournament win\nrates, all history', 'One-hot\nheroes', 'Recent\ntournament draft',
             'Recent tournament\n+ public draft']
    v = check['hero_variants']
    keys = ['all_time', 'one_hot', 'recent_pro', 'recent_pro_pub']
    val = [v[k]['validation_gain'] * 1000 for k in keys]
    test = [v[k]['test']['delta'] * 1000 for k in keys]
    low = [test[i] - v[k]['test']['ci_95'][0] * 1000 for i, k in enumerate(keys)]
    high = [v[k]['test']['ci_95'][1] * 1000 - test[i] for i, k in enumerate(keys)]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
    ax.bar(x - .18, val, .34, color=STONE, label='validation')
    ax.bar(x + .18, test, .34, color=[DIRE if t < 0 else RADIANT for t in test], label='test (95% CI)', yerr=[low, high],
           error_kw=dict(ecolor=TEXT, capsize=4, lw=1.2))
    for i in range(len(keys)):
        ax.text(i - .18, val[i] + .6, f'{val[i]:+.1f}', ha='center', fontsize=9)
        ax.text(i + .18, max(test[i] + high[i], 0) + .6, f'{test[i]:+.1f}', ha='center', fontsize=9, weight='bold')
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(title='Ways to use hero information: ROC-AUC gain over game state + Elo (minute 10)',
           ylabel='Gain, x 0.001 ROC-AUC')
    ax.set_xticks(x, names)
    ax.legend(loc='upper left')
    grid(ax)
    save(fig, 'hero_variants')


def ideas_tried(check):
    from src.extra_features import CANDIDATES
    other = check['other_ideas']['10']
    items = [(CANDIDATES[k], v) for k, v in check['validation_gain'].items()] + [
        ('Net worth momentum (9 features)', other['momentum_all']),
        ('Gold by hero, farm rank (6 features)', other['hero_gold_all']),
        ('Gold by lane (3 features)', other['lane_gold_all']),
        ('Comeback profile: centroid', other['comeback_centroid']),
        ('Comeback profile: similar matches', other['comeback_knn']),
        ('Recency-weighted training*', other['recency_walk_forward_mean']),
    ]
    items.sort(key=lambda kv: kv[1])
    values = [v * 1000 for _, v in items]
    fig, ax = plt.subplots(figsize=(8.8, 5.4), layout='constrained')
    ax.barh([name for name, _ in items], values, color=[DIRE if v < 0 else STONE for v in values])
    for i, v in enumerate(values):
        ax.text(v + (.1 if v >= 0 else -.1), i, f'{v:+.1f}', va='center', ha='left' if v >= 0 else 'right', fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvspan(-2, 2, color=GRID, alpha=.35, lw=0)
    ax.set(title='Ideas tested on top of the final model (minute 10)', xlabel='ROC-AUC gain, x 0.001',
           xlim=(min(values) - 1.8, max(values) + 1.8))
    fig.text(.5, -.02, '*walk-forward mean over 8 months; all others: validation gain. Grey band: within ±0.002 (noise level)',
             ha='center', fontsize=8, color=MUTED)
    save(fig, 'ideas_tried')


def comeback_teams(check):
    teams = pd.DataFrame(check['comeback_teams']).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout='constrained')
    ax.barh(teams.team, teams.comeback_rate * 100, color=RADIANT)
    for i, r in enumerate(teams.itertuples()):
        ax.text(r.comeback_rate * 100 + .6, i, f'{r.comebacks}/{r.behind} · Elo {r.rating:.0f}', va='center', fontsize=8.5)
    ax.axvline(check['overall_comeback_rate'] * 100, color=GOLD, ls='--', lw=1.6)
    ax.text(check['overall_comeback_rate'] * 100 + .5, -.9, f"average {check['overall_comeback_rate']:.0%}",
            color=GOLD, fontsize=9)
    ax.set(title='Teams that come back most often', xlabel='Comeback rate, %',
           xlim=(0, 75), ylim=(-1.4, len(teams) - .4))
    save(fig, 'comeback_teams')


def lead_value(view):
    """How often the team ahead in gold at 10:00 wins, by size of the lead."""
    rows = view['lead_10']
    labels = [f"{r['from'] // 1000}–{r['to'] // 1000}k" if r['to'] else f"{r['from'] // 1000}k+" for r in rows]
    rates = [r['leader_win_rate'] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout='constrained')
    ax.bar(labels, rates, color=GOLD, width=.68)
    for i, (rate, r) in enumerate(zip(rates, rows)):
        ax.text(i, rate + 1.2, f'{rate:.0f}%', ha='center', fontsize=11, weight='bold')
        ax.text(i, 3, f"n={r['n']:,}", ha='center', fontsize=7.5, color=BG)
    ax.axhline(50, color=MUTED, ls='--', lw=1.2)
    ax.text(1.01, 50, 'coin\nflip', transform=ax.get_yaxis_transform(), va='center', fontsize=9, color=MUTED)
    ax.set(title='How often the team ahead in gold at 10:00 wins', xlabel='Gold lead at 10:00',
           ylabel='Win rate of the leader, %', ylim=(0, 108))
    grid(ax)
    save(fig, 'lead_value')


def diagnostics(metrics, predictions):
    p = predictions[predictions.minute == 10]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.25), layout='constrained')
    ax = axes[0]
    for key, color in (('gold', GOLD), ('final', RADIANT)):
        fpr, tpr, _ = roc_curve(p.radiant_win, p[f'p_{key}'])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{NAMES[key]} ({metrics['10']['test'][key]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], '--', color=MUTED, alpha=.5)
    ax.set(title='ROC curve, minute 10', xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc='lower right', fontsize=8)
    ax = axes[1]
    cm = np.array(metrics['10']['test']['final']['confusion_matrix'])
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list('m', [PANEL, '#2f6b37']), vmin=0)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center', weight='bold', fontsize=15)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Dire', 'Radiant'], yticklabels=['Dire', 'Radiant'],
           xlabel='Predicted winner', ylabel='Actual winner', title='Confusion matrix, minute 10')
    save(fig, 'test_diagnostics')


def main():
    report = json.loads((ROOT / 'reports/metrics.json').read_text())
    data = pd.read_csv(ROOT / 'data/dota2_matches.csv', keep_default_na=False)
    predictions = pd.read_csv(ROOT / 'reports/test_predictions.csv')
    dataset_timeline(data)
    minute_curve(report['minute_curve'])
    model_comparison(report['minutes'])
    coefficients(report['minutes'])
    calibration(report['minutes'])
    diagnostics(report['minutes'], predictions)
    walk_forward(json.loads((ROOT / 'reports/walk_forward.json').read_text()))
    check = json.loads((ROOT / 'reports/feature_check.json').read_text())
    hero_variants(check)
    ideas_tried(check)
    comeback_teams(check)
    lead_value(json.loads((ROOT / 'reports/player_view.json').read_text()))


if __name__ == '__main__':
    main()
