"""Download tournament matches from the OpenDota Explorer API."""
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://api.opendota.com/api/explorer'
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
START, END = '2026-01-01', '2026-12-09'
PAGE = 1500

QUERY = """
SELECT m.match_id, m.start_time, m.radiant_win,
       m.radiant_gold_adv[1:11] AS gold, m.radiant_xp_adv[1:11] AS xp,
       m.series_id, l.name AS league,
       COALESCE(r.name, m.radiant_team_name) AS radiant,
       COALESCE(d.name, m.dire_team_name) AS dire
FROM matches m
LEFT JOIN leagues l USING (leagueid)
LEFT JOIN teams r ON r.team_id = m.radiant_team_id
LEFT JOIN teams d ON d.team_id = m.dire_team_id
WHERE m.start_time >= {start} AND m.start_time < {end}
  AND m.game_mode = 2 AND m.human_players = 10 AND m.duration > 600 AND m.leagueid > 0
  AND array_length(m.radiant_gold_adv, 1) >= 11 AND array_length(m.radiant_xp_adv, 1) >= 11
  AND m.radiant_win IS NOT NULL
  AND m.match_id < {before}
ORDER BY m.match_id DESC
LIMIT {limit}
"""


def timestamp(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def request(sql, attempts=4):
    """Run a query. The API allows about 60 calls a minute, so wait a minute after an error."""
    url = f'{API}?{urlencode({"sql": sql})}'
    req = Request(url, headers={'User-Agent': 'lane-to-throne'})
    for attempt in range(attempts):
        try:
            with urlopen(req, timeout=60) as response:
                data = json.load(response)
            if data.get('err'):
                raise RuntimeError(data['err'])
            return data['rows']
        except (URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
            time.sleep(60)


def download(start, end):
    matches = []
    before = 10 ** 12
    while True:
        rows = request(QUERY.format(start=timestamp(start), end=timestamp(end), before=before, limit=PAGE))
        matches += rows
        print(len(matches), 'matches')
        if len(rows) < PAGE:
            return matches
        before = rows[-1]['match_id']
        time.sleep(1)


def main():
    matches = download(START, END)
    with gzip.open(RAW / 'opendota_rows.jsonl.gz', 'wt', encoding='utf-8') as f:
        for match in matches:
            f.write(json.dumps(match, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
