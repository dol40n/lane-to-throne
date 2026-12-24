"""Download hero and hero-pair statistics from public games.

Ranked games at Divine 5 and above, longer than 10 minutes. Daily answers are cached in
data/raw/cache, so an interrupted download can be continued.
"""
import gzip
import json
import time

import pandas as pd

from src.collect import RAW, request, timestamp

CACHE = RAW / 'cache/pub_pairs_daily.jsonl.gz'
HERO_DAILY = RAW / 'pub_hero_daily.csv.gz'
PAIRS_WEEKLY = RAW / 'pub_pairs_weekly.csv.gz'
MIN_RANK = 75
START, END = '2026-01-01', '2026-12-12'


def day_query(day):
    """SQL for one UTC day (day = days since 1970-01-01)."""
    return pair_query(day * 86400, (day + 1) * 86400)


def pair_query(start, end):
    games = (f'FROM public_matches WHERE start_time >= {start} AND start_time < {end} '
             f'AND avg_rank_tier >= {MIN_RANK} AND lobby_type = 7 AND duration > 600')
    return f"""WITH m AS (SELECT radiant_team r, dire_team d, radiant_win w {games})
SELECT 'vs' t, x, y, count(*) n, sum(CASE WHEN w THEN 1 ELSE 0 END) k FROM m, unnest(r) x, unnest(d) y GROUP BY 2,3
UNION ALL
SELECT 's' t, x, y, count(*) n, sum(k) k FROM (
  SELECT x, y, CASE WHEN w THEN 1 ELSE 0 END k FROM m, unnest(r) x, unnest(r) y WHERE x < y
  UNION ALL SELECT x, y, CASE WHEN w THEN 0 ELSE 1 END k FROM m, unnest(d) x, unnest(d) y WHERE x < y) s GROUP BY 2,3"""


def download(start, end):
    """Fill the daily cache; days already in it are skipped (safe to re-run)."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if CACHE.exists():
        with gzip.open(CACHE, 'rt') as cache:
            done = {json.loads(line)['day'] for line in cache}
    for day in range(timestamp(start) // 86400, timestamp(end) // 86400):
        if day in done:
            continue
        rows = request(day_query(day))
        with gzip.open(CACHE, 'at') as cache:
            cache.write(json.dumps({'day': day, 'rows': [[r['t'] == 'vs', r['x'], r['y'], r['n'], r['k']]
                                                         for r in rows]}) + '\n')
        print('day', day, len(rows))
        time.sleep(1.2)


def compact():
    """Turn the daily cache into the two small files the model uses."""
    frames = []
    with gzip.open(CACHE, 'rt') as cache:
        for line in cache:
            record = json.loads(line)
            frame = pd.DataFrame(record['rows'], columns=['is_vs', 'hero_a', 'hero_b', 'games', 'wins'])
            frame['day'] = record['day']
            frames.append(frame)
    pairs = pd.concat(frames, ignore_index=True)
    pairs['kind'] = pairs.pop('is_vs').map({True: 'vs', False: 'syn'})

    # Hero totals per day: each hero meets 5 opponents per game, so divide "vs" sums by 5.
    vs = pairs[pairs.kind == 'vs']
    as_radiant = vs.groupby(['day', 'hero_a'])[['games', 'wins']].sum()
    as_dire = vs.assign(wins=vs.games - vs.wins).groupby(['day', 'hero_b'])[['games', 'wins']].sum()
    as_radiant.index.names = as_dire.index.names = ['day', 'hero']
    heroes = (as_radiant.add(as_dire, fill_value=0) / 5).round().astype(int).reset_index()
    heroes.to_csv(HERO_DAILY, index=False, lineterminator='\n')

    pairs['week'] = pairs.day // 7
    weekly = pairs.groupby(['week', 'kind', 'hero_a', 'hero_b'])[['games', 'wins']].sum().reset_index()
    weekly.to_csv(PAIRS_WEEKLY, index=False, lineterminator='\n')


if __name__ == '__main__':
    download(START, END)
    compact()
