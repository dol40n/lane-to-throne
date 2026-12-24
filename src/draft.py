"""Draft features from earlier tournament matches."""
import gzip
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/opendota_10min.jsonl.gz'
HERO_PRIOR = 20                  # a hero without history counts as 20 games at 50% and zero gold
WINDOW_GRID = (30, 60, 90, 180)  # days


def load_heroes(path=RAW):
    """Heroes of both teams for every match."""
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as archive:
        for line in archive:
            r = json.loads(line)
            rows.append({'match_id': r['match_id'],
                         'radiant_heroes': [p['h'] for p in r['players'] if p['r']],
                         'dire_heroes': [p['h'] for p in r['players'] if not p['r']]})
    return pd.DataFrame(rows)


def compute_draft(matches, window_days):
    """Strength of the picked heroes over the last window_days and their usual gold lead at 10:00."""
    ordered = matches.sort_values(['start_time_utc', 'match_id'])
    times = pd.to_datetime(ordered.start_time_utc)
    window = pd.Timedelta(days=window_days)
    history = {}   # hero -> queue of (time, won, gold lead at 10:00 from the hero's side)
    rows = []

    def hero_stats(hero, now):
        games = history.get(hero, deque())
        while games and games[0][0] < now - window:
            games.popleft()
        wins = sum(g[1] for g in games)
        gold = sum(g[2] for g in games)
        win_rate = (wins + HERO_PRIOR * 0.5) / (len(games) + HERO_PRIOR)
        return np.log(win_rate / (1 - win_rate)), gold / (len(games) + HERO_PRIOR)

    for match, now in zip(ordered.itertuples(), times):
        radiant = [hero_stats(h, now) for h in match.radiant_heroes]
        dire = [hero_stats(h, now) for h in match.dire_heroes]
        rows.append({'match_id': match.match_id,
                     'pro_draft_strength': sum(s for s, _ in radiant) - sum(s for s, _ in dire),
                     'pro_draft_gold10': sum(g for _, g in radiant) - sum(g for _, g in dire)})
        for heroes, won, gold in ((match.radiant_heroes, match.radiant_win, match.gold_diff_10),
                                  (match.dire_heroes, 1 - match.radiant_win, -match.gold_diff_10)):
            for hero in heroes:
                history.setdefault(hero, deque()).append((now, won, gold))
    return pd.DataFrame(rows)


def add_heroes(matches):
    with_heroes = matches.merge(load_heroes(), on='match_id', how='left', validate='one_to_one')
    if with_heroes.radiant_heroes.isna().any():
        raise ValueError('Heroes are missing for some matches: run python -m src.collect_extra')
    return with_heroes


def add_draft(matches, window_days):
    with_heroes = matches if 'radiant_heroes' in matches else add_heroes(matches)
    with_heroes = with_heroes.drop(columns=['pro_draft_strength', 'pro_draft_gold10'], errors='ignore')
    return with_heroes.merge(compute_draft(with_heroes, window_days), on='match_id', validate='one_to_one')
