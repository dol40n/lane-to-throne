import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.build_dataset import GOLD, XP
from src.draft import compute_draft
from src.elo import add_elo, compute_elo
from src.experiment import bootstrap_difference, features, score, validate_dataset
from src.extra_features import team_history
from src.player_view import lead_table, rate_gap
from src.pub_features import PublicStats, _cumulative, compute_pub

ROOT = Path(__file__).resolve().parents[1]


def toy_matches():
    """Three matches between the same teams in a row."""
    return pd.DataFrame({
        'match_id': [1, 2, 3],
        'start_time_utc': ['2026-01-01T10:00:00Z', '2026-01-01T12:00:00Z', '2026-01-01T14:00:00Z'],
        'radiant': ['A', 'A', 'B'],
        'dire': ['B', 'B', 'A'],
        'radiant_win': [1, 1, 0],
        'gold_diff_10': [-800, -800, 500],
        'radiant_heroes': [[1, 2, 3, 4, 5]] * 3,
        'dire_heroes': [[6, 7, 8, 9, 10]] * 3,
    })


class EloTests(unittest.TestCase):
    def test_first_match(self):
        self.assertEqual(compute_elo(toy_matches(), 32).loc[0, 'elo_diff'], 0)

    def test_no_leakage(self):
        """Flip the result of match 2: its pre-match rating must not change, the next one must."""
        a, b = toy_matches(), toy_matches()
        b.loc[1, 'radiant_win'] = 0
        elo_a, elo_b = compute_elo(a, 32), compute_elo(b, 32)
        self.assertEqual(elo_a.loc[1, 'elo_diff'], elo_b.loc[1, 'elo_diff'])
        self.assertNotEqual(elo_a.loc[2, 'elo_diff'], elo_b.loc[2, 'elo_diff'])

    def test_winner_gains(self):
        elo = compute_elo(toy_matches(), 32)
        self.assertGreater(elo.loc[1, 'elo_radiant'], 1500)
        self.assertLess(elo.loc[1, 'elo_dire'], 1500)

    def test_unknown_team(self):
        m = toy_matches()
        m.loc[0, 'dire'] = ''
        self.assertEqual(compute_elo(m, 32).loc[1, 'elo_radiant'], 1500)


class DraftTests(unittest.TestCase):
    def test_no_leakage(self):
        a, b = toy_matches(), toy_matches()
        b.loc[1, 'radiant_win'] = 0
        fa, fb = compute_draft(a, 90).set_index('match_id'), compute_draft(b, 90).set_index('match_id')
        pd.testing.assert_series_equal(fa.loc[2], fb.loc[2])
        self.assertNotEqual(fa.loc[3, 'pro_draft_strength'], fb.loc[3, 'pro_draft_strength'])

    def test_window(self):
        a = toy_matches()
        a.loc[2, 'start_time_utc'] = '2026-06-01T00:00:00Z'
        self.assertEqual(compute_draft(a, 30).set_index('match_id').loc[3, 'pro_draft_strength'], 0)

    def test_team_history(self):
        a, b = toy_matches(), toy_matches()
        b.loc[1, 'radiant_win'] = 0
        fa, fb = team_history(a)[0].set_index('match_id'), team_history(b)[0].set_index('match_id')
        pd.testing.assert_series_equal(fa.loc[2], fb.loc[2])
        self.assertNotEqual(fa.loc[3, 'team_comeback'], fb.loc[3, 'team_comeback'])


def fake_public_stats(day_with_data, week_with_data, heroes=12, days=30, weeks=4):
    """Public statistics that are empty except for one day and one week."""
    stats = PublicStats.__new__(PublicStats)
    stats.day0, stats.week0 = 0, 0
    games, wins = np.zeros((days, heroes), np.int64), np.zeros((days, heroes), np.int64)
    games[day_with_data, 1], wins[day_with_data, 1] = 1000, 900            # hero 1 dominates that day
    stats.hero_games, stats.hero_wins = _cumulative(games), _cumulative(wins)
    pair = np.zeros((weeks, heroes, heroes), np.int64)
    pair_wins = pair.copy()
    pair[week_with_data, 1, 6], pair_wins[week_with_data, 1, 6] = 1000, 900  # hero 1 crushes hero 6
    stats.vs_n, stats.vs_k = _cumulative(pair), _cumulative(pair_wins)
    stats.syn_n, stats.syn_k = _cumulative(pair), _cumulative(pair_wins)
    stats.pair_hero_games = _cumulative(np.zeros((weeks, heroes), np.int64))
    stats.pair_hero_wins = _cumulative(np.zeros((weeks, heroes), np.int64))
    return stats


class PublicDraftTests(unittest.TestCase):
    match = toy_matches().iloc[[0]].assign(start_time_utc='1970-01-15T12:00:00Z')   # day 14, week 2

    def test_same_day_ignored(self):
        f = compute_pub(self.match, fake_public_stats(day_with_data=14, week_with_data=2), 7, 2).iloc[0]
        self.assertEqual(f.pub_draft_strength, 0)
        self.assertEqual(f.pub_counter, 0)

    def test_earlier_days_used(self):
        f = compute_pub(self.match, fake_public_stats(day_with_data=13, week_with_data=1), 7, 2).iloc[0]
        self.assertGreater(f.pub_draft_strength, 0)
        self.assertGreater(f.pub_counter, 0)


class FeatureTests(unittest.TestCase):
    def test_minute_5(self):
        row = (dict(zip(GOLD, range(11))) | dict(zip(XP, range(0, -11, -1)))
               | {'elo_diff': 40, 'pro_draft_strength': .5, 'pro_draft_gold10': -300,
                  'pub_draft_strength': .2, 'pub_counter': .1, 'pub_synergy': -.1})
        df = pd.DataFrame([row])
        early = features(df, 5)
        self.assertEqual(early.loc[0, 'gold_diff'], 5)
        self.assertEqual(early.loc[0, 'xp_diff'], -5)
        self.assertEqual(len(early.columns), 8)
        df[GOLD[6:] + XP[6:]] = 99999          # corrupt minutes 6-10
        pd.testing.assert_frame_equal(features(df, 5), early)


class MetricTests(unittest.TestCase):
    def test_comebacks(self):
        stats = score([1, 0, 1, 0], [.75, .65, .85, .1], [-500, 500, 0, -2000])
        self.assertEqual((stats['comeback_n'], stats['comeback_called'], stats['comeback_detected']), (2, 1, 1))
        self.assertEqual(stats['comeback_recall'], .5)
        self.assertEqual(stats['comeback_precision'], 1.0)

    def test_no_comebacks_predicted(self):
        stats = score([1, 0], [.3, .7], [-500, 500])
        self.assertEqual(stats['comeback_recall'], 0.0)
        self.assertIsNone(stats['comeback_precision'])

    def test_bootstrap_same_model(self):
        p = np.array([.8, .4, .9, .1, .75, .25, .6, .2])
        result = bootstrap_difference(np.array([1, 0] * 4), p, p, np.repeat([1, 2, 3, 4], 2), repetitions=50)
        self.assertEqual(result['ci_95'], [0, 0])


class PlayerViewTests(unittest.TestCase):
    def test_lead_table(self):
        df = pd.DataFrame({'gold_diff_10': [500, -500, 1500, -2500, 0], 'radiant_win': [1, 0, 0, 1, 1]})
        rows = {r['from']: r for r in lead_table(df)}
        self.assertEqual((rows[0]['n'], rows[0]['leader_win_rate']), (2, 1.0))
        self.assertEqual((rows[1000]['leader_win_rate'], rows[2000]['leader_win_rate']), (0.0, 0.0))

    def test_rate_gap(self):
        won = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        a = np.array([True, False] * 4)
        result = rate_gap(won, a, ~a, np.repeat([1, 2, 3, 4], 2))
        self.assertEqual(result['gap'], 0)
        self.assertEqual((result['n_a'], result['n_b']), (4, 4))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.read_csv(ROOT / 'data/dota2_matches.csv', keep_default_na=False)

    def test_dataset(self):
        validate_dataset(self.df)
        self.assertEqual(len(self.df), json.loads((ROOT / 'data/dota2_matches.json').read_text())['rows'])

    def test_series_across_splits(self):
        broken = self.df.copy()
        series = broken.loc[broken.split.eq('train') & broken.series_id.gt(0), 'series_id'].iloc[0]
        broken.loc[broken.index[-1], 'series_id'] = series
        with self.assertRaisesRegex(ValueError, 'series spans'):
            validate_dataset(broken)

    def test_elo_no_missing(self):
        self.assertFalse(add_elo(self.df, 32).elo_diff.isna().any())

    def test_saved_predictions(self):
        test = self.df[self.df.split == 'test']
        saved = pd.read_csv(ROOT / 'reports/test_predictions.csv')
        for minute in (5, 10):
            part = saved[saved.minute == minute]
            self.assertEqual(part.match_id.tolist(), test.match_id.tolist())
            self.assertTrue(part.filter(regex='^p_').apply(lambda s: s.between(0, 1)).all().all())


if __name__ == '__main__':
    unittest.main()
