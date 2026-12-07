# Predicting MLB Strikeout Rates

## Research question

Do whiff percentage and swing percentage improve predictions of an MLB pitcher's next-season strikeout rate (K%) beyond current-season K% alone?

## Data

Baseball Savant custom leaderboard data covers the 2021–2025 regular seasons, with a minimum of 20 innings pitched per pitcher per season. The dataset contains 2,746 pitcher-season records.

| Column | Description |
| --- | --- |
| `last_name, first_name` | Pitcher's name |
| `player_id` | Unique player identifier |
| `year` | Season |
| `pa` | Batters faced |
| `k_percent` | Strikeouts divided by batters faced, multiplied by 100 |
| `whiff_percent` | Swinging misses divided by swings, multiplied by 100 |
| `swing_percent` | Swings divided by pitches, multiplied by 100 |

Percentages are stored on a 0–100 scale. A value of `25` represents 25%.

[Data source — Baseball Savant Custom Leaderboard](https://baseballsavant.mlb.com/leaderboard/custom)

## Running the project

Install the Python dependencies using the interpreter that will run the analysis.

```bash
python3 -m pip install pandas scikit-learn matplotlib statsmodels
```

From the repository root, run the analysis.

```bash
python3 scripts/project.py
```

The script should load `data/stats.csv` relative to the repository root and write `regression_table.md` beside `presentation.qmd`. It prints sample counts, model performance, coefficient estimates, and the Hunter Greene example. Run the analysis before rendering the slides so the regression table is available.

[Quarto installation](https://quarto.org/docs/get-started/)

## References

- [Baseball Savant Custom Leaderboard](https://baseballsavant.mlb.com/leaderboard/custom)
- [scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [scikit-learn mean_absolute_error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html)
- [scikit-learn r2_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)
- [statsmodels OLS](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html)
- [Quarto Reveal.js presentations](https://quarto.org/docs/presentations/revealjs/)
- [Linear regression tutorial referenced during development](https://www.youtube.com/watch?v=Lm8Mn19kyKM)
