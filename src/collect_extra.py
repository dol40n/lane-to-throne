"""Download heroes and in-game statistics at 10:00 for the matches in the dataset."""
import gzip
import json
import time

import pandas as pd

from src.collect import request
from src.experiment import CSV, ROOT

OUT = ROOT / 'data/raw/opendota_10min.jsonl.gz'
BATCH = 500


def query(match_ids):
    ids = ','.join(map(str, match_ids))
    return f"""
WITH p AS (
  SELECT pm.match_id, pm.player_slot < 128 AS radiant, pm.hero_id,
         COALESCE(pm.lh_t[11], -1) AS lh10, pm.gold_t[6] AS gold5, pm.gold_t[11] AS gold10, pm.lane_role,
         (SELECT count(*) FROM unnest(pm.kills_log) k WHERE (k->>'time')::int <= 600) AS kills10,
         (SELECT count(*) FROM unnest(pm.obs_log) w WHERE (w->>'time')::int <= 600) AS obs10
  FROM player_matches pm WHERE pm.match_id IN ({ids})
), o AS (
  SELECT m.match_id, m.first_blood_time,
    (SELECT count(*) FROM unnest(m.objectives) x WHERE x->>'type' = 'building_kill'
       AND (x->>'time')::int <= 600 AND x->>'key' LIKE '%badguys%tower%') AS dire_towers_lost10,
    (SELECT count(*) FROM unnest(m.objectives) x WHERE x->>'type' = 'building_kill'
       AND (x->>'time')::int <= 600 AND x->>'key' LIKE '%goodguys%tower%') AS radiant_towers_lost10,
    (SELECT (x->>'player_slot')::int FROM unnest(m.objectives) x
       WHERE x->>'type' = 'CHAT_MESSAGE_FIRSTBLOOD' LIMIT 1) AS fb_slot
  FROM matches m WHERE m.match_id IN ({ids})
)
SELECT o.*, json_agg(json_build_object('r', p.radiant, 'h', p.hero_id, 'lh', p.lh10,
                                       'k', p.kills10, 'w', p.obs10, 'g5', p.gold5, 'g10', p.gold10,
                                       'lane', p.lane_role)) AS players
FROM o JOIN p USING (match_id)
GROUP BY o.match_id, o.first_blood_time, o.dire_towers_lost10, o.radiant_towers_lost10, o.fb_slot"""


def main():
    match_ids = sorted(pd.read_csv(CSV, usecols=['match_id']).match_id)
    rows = []
    for start in range(0, len(match_ids), BATCH):
        rows += request(query(match_ids[start:start + BATCH]))
        print(f'{len(rows)}/{len(match_ids)}', flush=True)
        time.sleep(1.1)
    if len(rows) != len(match_ids):
        raise RuntimeError('Data did not arrive for every match')
    with gzip.open(OUT, 'wt', encoding='utf-8') as f:
        for row in sorted(rows, key=lambda r: r['match_id']):
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
