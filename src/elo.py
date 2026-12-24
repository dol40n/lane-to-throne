"""Elo ratings of teams before each match."""
import pandas as pd

START_RATING = 1500


def expected_score(rating_a, rating_b):
    """Probability that team A beats team B according to the Elo model."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def _update(ratings, radiant, dire, radiant_win, k):
    """Apply one result. Matches with an unknown or identical team are skipped."""
    if not (radiant and dire and radiant != dire):
        return False
    r_radiant = ratings.get(radiant, START_RATING)
    r_dire = ratings.get(dire, START_RATING)
    change = k * (radiant_win - expected_score(r_radiant, r_dire))
    ratings[radiant] = r_radiant + change
    ratings[dire] = r_dire - change
    return True


def compute_elo(matches, k):
    """Ratings of both teams before every match, in order of start time."""
    ratings = {}
    rows = []
    for match in matches.sort_values(['start_time_utc', 'match_id']).itertuples():
        rows.append({'match_id': match.match_id,
                     'elo_radiant': ratings.get(match.radiant, START_RATING),
                     'elo_dire': ratings.get(match.dire, START_RATING)})
        _update(ratings, match.radiant, match.dire, match.radiant_win, k)
    elo = pd.DataFrame(rows).set_index('match_id')
    elo['elo_diff'] = elo['elo_radiant'] - elo['elo_dire']
    return elo.loc[matches['match_id']].reset_index()


def add_elo(matches, k):
    return matches.merge(compute_elo(matches, k), on='match_id', how='left', validate='one_to_one')


def final_ratings(matches, k):
    """Ratings after the last match."""
    ratings, games = {}, {}
    for match in matches.sort_values(['start_time_utc', 'match_id']).itertuples():
        if _update(ratings, match.radiant, match.dire, match.radiant_win, k):
            for team in (match.radiant, match.dire):
                games[team] = games.get(team, 0) + 1
    return pd.DataFrame({'rating': ratings, 'games': games}).sort_values('rating', ascending=False)
