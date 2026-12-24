"""Gold momentum, gold by hero and lane, similarity to past comebacks, recency weights."""
import gzip
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.draft import RAW
from src.experiment import GRIDS, features, make_model
from src.walk_forward import MONTHS

HALF_LIVES = (14, 21, 30, 60)


def load_player_gold():
    """Gold of the players at 5:00 and 10:00, richest first, and the top gold on each lane."""
    rows = []
    with gzip.open(RAW, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            row = {'match_id': r['match_id']}
            for side in ('r', 'd'):
                team = [p for p in r['players'] if p['r'] == (side == 'r')]
                for minute in (5, 10):
                    gold = sorted([p[f'g{minute}'] for p in team], reverse=True)
                    for i in range(5):
                        row[f'{side}{minute}_{i}'] = gold[i]
                for lane in (1, 2, 3):
                    row[f'{side}_lane{lane}'] = max([p['g10'] for p in team if p['lane'] == lane], default=0)
            rows.append(row)
    return pd.DataFrame(rows)


def momentum_features(df, minute):
    gold = df[[f'gold_diff_{i:02}' for i in range(minute + 1)]].to_numpy(float)
    xp = df[[f'xp_diff_{i:02}' for i in range(minute + 1)]].to_numpy(float)
    leader = np.sign(gold[:, -1])
    swings = (np.diff(np.sign(gold[:, 1:]), axis=1) != 0).sum(axis=1)

    out = pd.DataFrame(index=df.index)
    out['gold_slope_3'] = gold[:, -1] - gold[:, -4]
    out['gold_slope_1'] = gold[:, -1] - gold[:, -2]
    out['gold_acceleration'] = (gold[:, -1] - gold[:, -3]) - (gold[:, -3] - gold[:, -5])
    out['max_lead'] = np.abs(gold).max(axis=1) * leader
    out['peak_sum'] = gold.max(axis=1) + gold.min(axis=1)
    out['share_ahead'] = (gold[:, 1:] > 0).mean(axis=1)
    out['lead_swings'] = swings * leader
    out['xp_slope_3'] = xp[:, -1] - xp[:, -4]
    out['gold_minus_xp_trend'] = out.gold_slope_3 - out.xp_slope_3
    return out


def hero_gold_features(df, minute):
    """Gold difference between heroes of the same farm rank, and how concentrated the gold is."""
    radiant = df[[f'r{minute}_{i}' for i in range(5)]].to_numpy()
    dire = df[[f'd{minute}_{i}' for i in range(5)]].to_numpy()
    out = pd.DataFrame(index=df.index)
    for i in range(5):
        out[f'rank{i + 1}_gold_diff'] = radiant[:, i] - dire[:, i]
    out['concentration_diff'] = radiant[:, 0] / radiant.sum(axis=1) - dire[:, 0] / dire.sum(axis=1)
    return out


def lane_gold_features(df):
    out = pd.DataFrame(index=df.index)
    for lane in (1, 2, 3):
        out[f'lane{lane}'] = df[f'r_lane{lane}'] - df[f'd_lane{lane}']
    return out


def comeback_similarity(x, y, train, k=200):
    """Similarity to earlier comebacks: distance to the centroids and the k nearest matches.

    Matches are mirrored to the side of the trailing team, and the scores are mirrored back.
    """
    x = x.to_numpy()
    sign = np.sign(x[:, 0])
    x = -sign[:, None] * x
    comeback = ((sign < 0) & (y == 1)) | ((sign > 0) & (y == 0))
    train = train & (sign != 0)
    z = (x - x[train].mean(axis=0)) / x[train].std(axis=0)

    center_yes = z[train & comeback].mean(axis=0)
    center_no = z[train & ~comeback].mean(axis=0)
    centroid = np.linalg.norm(z - center_no, axis=1) - np.linalg.norm(z - center_yes, axis=1)

    train_rows = np.flatnonzero(train)
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(z[train]).kneighbors(z, return_distance=False)
    rate = np.empty(len(z))
    for i in range(len(z)):
        similar = train_rows[neighbours[i]]
        similar = similar[similar != i][:k]    # a training match is its own nearest neighbour
        rate[i] = (comeback[similar].sum() + 1) / (k + 2)
    knn = np.log(rate / (1 - rate))
    return -sign * centroid, -sign * knn, center_yes - center_no


def fit_auc(x, y, train, test, C, weights=None):
    model = make_model('logistic', {'C': C})
    if weights is None:
        model.fit(x[train], y[train])
    else:
        model.fit(x[train], y[train], logisticregression__sample_weight=weights[train])
    return roc_auc_score(y[test], model.predict_proba(x[test])[:, 1])


def recency_weights(df, train, half_life):
    start = pd.to_datetime(df.start_time_utc)
    age = (start[train].max() - start).dt.total_seconds().to_numpy() / 86400
    return 0.5 ** (age / half_life)


def recency(df, x, y, train, val, C):
    """Pick the half-life on validation, then check it month by month."""
    best = 0
    for half_life in HALF_LIVES:
        weights = recency_weights(df, train, half_life)
        for params in GRIDS['logistic']:
            auc = fit_auc(x, y, train, val, params['C'], weights)
            if auc > best:
                best, best_half_life, best_C = auc, half_life, params['C']

    month = df.start_time_utc.str[:7].to_numpy()
    gains = []
    for m in MONTHS:
        past, now = month < m, month == m
        weights = recency_weights(df, past, best_half_life)
        gains.append(fit_auc(x, y, past, now, best_C, weights) - fit_auc(x, y, past, now, C))
    return best, best_half_life, np.array(gains)


def other_ideas(df, minute, C):
    """Validation gain of each idea on top of the final model."""
    df = df.merge(load_player_gold(), on='match_id')
    y = df.radiant_win.to_numpy()
    train = (df.split == 'train').to_numpy()
    val = (df.split == 'validation').to_numpy()
    base = features(df, minute)
    base_auc = fit_auc(base, y, train, val, C)

    def gain(new):
        return fit_auc(pd.concat([base, new], axis=1), y, train, val, C) - base_auc

    result = {}
    for name, group in (('momentum', momentum_features(df, minute)), ('hero_gold', hero_gold_features(df, minute))):
        result[f'{name}_best_single'] = max(gain(group[column]) for column in group)
        result[f'{name}_all'] = gain(group)

    centroid, knn, direction = comeback_similarity(base, y, train)
    result['comeback_centroid'] = gain(pd.Series(centroid, name='centroid'))
    result['comeback_knn'] = gain(pd.Series(knn, name='knn'))
    if minute == 10:
        result['lane_gold_all'] = gain(lane_gold_features(df))

    weights = make_model('logistic', {'C': C}).fit(base[train], y[train])[-1].coef_[0]
    cosine = direction @ weights / np.linalg.norm(direction) / np.linalg.norm(weights)
    result['comeback_direction_cosine'] = cosine

    best, half_life, monthly = recency(df, base, y, train, val, C)
    result['recency_validation'] = best - base_auc
    result['recency_half_life_days'] = half_life
    result['recency_walk_forward_mean'] = monthly.mean()
    result['recency_walk_forward_months_better'] = int((monthly > 0).sum())
    return result
