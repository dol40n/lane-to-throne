# Lane to Throne

Predicting the winner of a professional Dota 2 match from its first ten minutes.

The obvious guess at minute 10 is that the team with more gold wins, and it is right 68% of the time. I wanted to see how much team strength and the draft add to that.

![Test ROC-AUC by game minute](reports/figures/minute_curve.png)

By Nurbek Kenes, final project for a machine learning course.

## Results

Test set: 1,311 tournament matches, October to December 2026, prediction at 10:00.

| Model | ROC-AUC | Accuracy | Log loss |
|---|---|---|---|
| Team with more gold wins | 0.759 | 68.0% | 0.581 |
| Logistic regression: gold, XP | 0.762 | 68.4% | 0.581 |
| + Elo | 0.782 | 69.5% | 0.566 |
| + tournament draft statistics | 0.795 | 71.2% | 0.556 |
| + public-game draft statistics, calibrated | **0.806** | **72.3%** | **0.534** |
| Random forest, all features | 0.791 | 71.2% | 0.563 |
| Gradient boosting, all features | 0.794 | 71.7% | 0.554 |

The gain over the gold rule is 0.047 ROC-AUC (95% CI 0.033 to 0.061, bootstrap over series). At 5:00 the model reaches 0.746, which the gold rule only gets to at 9:00.

Some things I learned along the way:

- A 100-point Elo advantage is worth about as much to the model as 950 gold at 10:00.
- With a 1-4k lead, late-game drafts win 71.3% of the time and early-game drafts 67.5%.
- Learning a fixed strength for every hero looked good on validation and gave nothing on test. Win rates over a recent window worked.
- Kills, towers, last hits, wards and the shape of the gold curve added nothing on top of the current gold lead.

The [notebook](lane_to_throne.ipynb) has the full analysis, including the ideas that failed.

## Data

15,847 tournament matches from 1 January to 8 December 2026, plus hero statistics from about 8.2 million public games at Divine 5 and above. Everything comes from the [OpenDota](https://www.opendota.com) Explorer API. The raw snapshots are in `data/raw`, and the SQL queries are in the `src/collect*.py` scripts.

The split is by date: training before August, validation in August and September, test from October. Series that cross a boundary are dropped.

## Features

All features are Radiant minus Dire.

- `gold_diff`, `xp_diff`: state of the game at the prediction minute
- `elo_diff`: team ratings before the match
- `pro_draft_strength`, `pro_draft_gold10`: how often the picked heroes won in tournaments over the last 180 days, and how far ahead they usually were at 10:00
- `pub_draft_strength`, `pub_counter`, `pub_synergy`: hero win rates, matchups and pairs in public games

Elo and tournament draft statistics are updated in order of match start time, so a match that is still being played can already count for one that starts a little later. Delaying every result by 40 or 70 minutes gives a test ROC-AUC of 0.806 and 0.804, so this hardly matters.

## Running it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests

python -m src.build_dataset     # raw snapshot to CSV
python -m src.experiment        # training and test metrics, 1-2 minutes
python -m src.walk_forward      # month-by-month evaluation
python -m src.extra_features    # ideas that did not make it
python -m src.player_view       # the model in gold equivalents
python -m src.figures
```

To download the data again, run `src.collect`, `src.build_dataset`, `src.collect_extra` and `src.collect_pub`, in that order. It takes about 30 minutes.

## Limitations

- Almost half of the training matches come from three online leagues that are much less common in the test period. This may be why the raw probabilities were too cautious and needed rescaling.
- I compared several feature ideas on the same test period. The monthly evaluation helps, but its settings were also tuned on two of the eight months.
- A team that changes its name starts again at 1500 Elo.
- OpenDota parses matches after they end, so live predictions would need another data source.

Dota 2 is a trademark of Valve. This project is not affiliated with Valve or OpenDota.

The code is released under the [MIT license](LICENSE). The match data comes from OpenDota.
