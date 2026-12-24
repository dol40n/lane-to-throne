"""Draft features from public games: hero strength, counters and synergies.

A match only uses public games from earlier days (strength) and earlier weeks (pairs).
"""
import numpy as np
import pandas as pd

from src.collect_pub import HERO_DAILY, PAIRS_WEEKLY

PRIOR_STRENGTH = 50          # pseudo-games at 50% for a hero win rate
PRIOR_PAIR = 50              # pseudo-games at the "expected" rate for a hero pair
STRENGTH_DAYS_GRID = (7, 14, 30)
MATCHUP_WEEKS_GRID = (4, 13, 26)


def _logit(p):
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _cumulative(array):
    """Prefix sums along time with a leading zero: sum over [a, b) = c[b] - c[a]."""
    return np.concatenate([np.zeros((1,) + array.shape[1:], np.int64), np.cumsum(array, 0, dtype=np.int64)])


class PublicStats:
    """Public-game statistics as prefix sums, so that any window is a subtraction."""

    def __init__(self, heroes_count=160):
        h = heroes_count
        daily = pd.read_csv(HERO_DAILY)
        self.day0 = int(daily.day.min())
        days = int(daily.day.max()) - self.day0 + 1
        games, wins = np.zeros((days, h), np.int64), np.zeros((days, h), np.int64)
        np.add.at(games, (daily.day - self.day0, daily.hero), daily.games)
        np.add.at(wins, (daily.day - self.day0, daily.hero), daily.wins)
        self.hero_games, self.hero_wins = _cumulative(games), _cumulative(wins)

        weekly = pd.read_csv(PAIRS_WEEKLY)
        self.week0 = int(weekly.week.min())
        weeks = int(weekly.week.max()) - self.week0 + 1
        arrays = {name: np.zeros((weeks, h, h), np.int64) for name in ('vs_n', 'vs_k', 'syn_n', 'syn_k')}
        for kind, part in weekly.groupby('kind'):
            idx = (part.week - self.week0, part.hero_a, part.hero_b)
            np.add.at(arrays[f'{kind}_n'], idx, part.games)
            np.add.at(arrays[f'{kind}_k'], idx, part.wins)
        # "a against b" regardless of side: games and wins of hero a
        vs_n = arrays['vs_n'] + arrays['vs_n'].transpose(0, 2, 1)
        vs_k = arrays['vs_k'] + (arrays['vs_n'] - arrays['vs_k']).transpose(0, 2, 1)
        syn_n = arrays['syn_n'] + arrays['syn_n'].transpose(0, 2, 1)
        syn_k = arrays['syn_k'] + arrays['syn_k'].transpose(0, 2, 1)
        self.vs_n, self.vs_k = _cumulative(vs_n), _cumulative(vs_k)
        self.syn_n, self.syn_k = _cumulative(syn_n), _cumulative(syn_k)
        self.pair_hero_games = _cumulative(vs_n.sum(2) // 5)
        self.pair_hero_wins = _cumulative(vs_k.sum(2) // 5)


def compute_pub(matches, stats, strength_days, matchup_weeks):
    """pub_draft_strength, pub_counter and pub_synergy for every match."""
    day = (pd.to_datetime(matches.start_time_utc) - pd.Timestamp('1970-01-01', tz='UTC')).dt.days.to_numpy()
    radiant = np.array(matches.radiant_heroes.tolist())
    dire = np.array(matches.dire_heroes.tolist())

    hi = np.clip(day - stats.day0, 0, len(stats.hero_games) - 1)
    lo = np.clip(day - strength_days - stats.day0, 0, len(stats.hero_games) - 1)
    games = stats.hero_games[hi] - stats.hero_games[lo]
    wins = stats.hero_wins[hi] - stats.hero_wins[lo]
    strength = _logit((wins + PRIOR_STRENGTH / 2) / (games + PRIOR_STRENGTH))
    pub_draft_strength = (np.take_along_axis(strength, radiant, 1).sum(1)
                          - np.take_along_axis(strength, dire, 1).sum(1))

    week = day // 7
    hi_w = np.clip(week - stats.week0, 0, len(stats.vs_n) - 1)
    lo_w = np.clip(week - matchup_weeks - stats.week0, 0, len(stats.vs_n) - 1)
    hero_games = stats.pair_hero_games[hi_w] - stats.pair_hero_games[lo_w]
    hero_wins = stats.pair_hero_wins[hi_w] - stats.pair_hero_wins[lo_w]
    s = _logit((hero_wins + PRIOR_STRENGTH / 2) / (hero_games + PRIOR_STRENGTH))
    s_radiant, s_dire = np.take_along_axis(s, radiant, 1), np.take_along_axis(s, dire, 1)

    def window(cum, a, b):
        return cum[hi_w[:, None, None], a, b] - cum[lo_w[:, None, None], a, b]

    def residual(n, k, expected):
        """Result of the pair compared with what the two heroes' strengths predict, in log-odds."""
        return _logit((k + PRIOR_PAIR * expected) / (n + PRIOR_PAIR)) - _logit(expected)

    a, b = radiant[:, :, None], dire[:, None, :]
    expected = _sigmoid(s_radiant[:, :, None] - s_dire[:, None, :])
    pub_counter = residual(window(stats.vs_n, a, b), window(stats.vs_k, a, b), expected).sum((1, 2))

    upper = np.triu_indices(5, 1)

    def synergy(team, s_team):
        n = window(stats.syn_n, team[:, :, None], team[:, None, :])
        k = window(stats.syn_k, team[:, :, None], team[:, None, :])
        expected = _sigmoid(s_team[:, :, None] + s_team[:, None, :])
        return residual(n, k, expected)[:, upper[0], upper[1]].sum(1)

    pub_synergy = synergy(radiant, s_radiant) - synergy(dire, s_dire)
    return pd.DataFrame({'match_id': matches.match_id.to_numpy(), 'pub_draft_strength': pub_draft_strength,
                         'pub_counter': pub_counter, 'pub_synergy': pub_synergy})


def add_pub(matches, stats, strength_days, matchup_weeks):
    base = matches.drop(columns=['pub_draft_strength', 'pub_counter', 'pub_synergy'], errors='ignore')
    return base.merge(compute_pub(base, stats, strength_days, matchup_weeks), on='match_id', validate='one_to_one')
