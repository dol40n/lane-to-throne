"""Build data/dota2_matches.csv from the raw OpenDota snapshot and split it by date."""
import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/opendota_rows.jsonl.gz'
CSV = ROOT / 'data/dota2_matches.csv'
VAL_START, TEST_START = '2026-08-01', '2026-10-01'
GOLD = [f'gold_diff_{i:02}' for i in range(11)]
XP = [f'xp_diff_{i:02}' for i in range(11)]


def load_raw(path=RAW):
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if None in r['gold'] or None in r['xp']:
                continue
            row = {
                'match_id': r['match_id'],
                'start_time_utc': r['start_time'],
                'series_id': r['series_id'] or 0,
                'league': (r['league'] or '').strip(),
                'radiant': (r['radiant'] or '').strip(),
                'dire': (r['dire'] or '').strip(),
                'split': 'train',
                'radiant_win': int(r['radiant_win']),
            }
            row.update(zip(GOLD, r['gold']))
            row.update(zip(XP, r['xp']))
            rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates('match_id').sort_values(['start_time_utc', 'match_id'])
    df['start_time_utc'] = pd.to_datetime(df.start_time_utc, unit='s').dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    return df


def add_split(df):
    """Split by date and drop series that cross a boundary."""
    df.loc[df.start_time_utc >= VAL_START, 'split'] = 'validation'
    df.loc[df.start_time_utc >= TEST_START, 'split'] = 'test'
    parts = df[df.series_id > 0].groupby('series_id').split.nunique()
    crossing = parts[parts > 1].index
    return df[~df.series_id.isin(crossing)]


def main():
    raw = load_raw()
    df = add_split(raw)
    df.to_csv(CSV, index=False, lineterminator='\n')

    summary = {'rows': len(df), 'purged_matches': len(raw) - len(df), 'split': {}}
    for name, part in df.groupby('split', sort=False):
        summary['split'][name] = {
            'n': len(part),
            'first': part.start_time_utc.iloc[0],
            'last': part.start_time_utc.iloc[-1],
            'radiant_share': part.radiant_win.mean(),
        }
    CSV.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
