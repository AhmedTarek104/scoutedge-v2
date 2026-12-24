# ScoutEdge v2: football recruitment tool

A football recruitment platform designed around Al Ahly SC's squad needs, covering **3,025 players across 13 leagues** with market value intelligence, similarity search, and squad gap analysis.

The hosted app is offline. To run it yourself, see [Local setup](#local-setup).

---

> Independent portfolio project. Not commissioned by or affiliated with Al Ahly SC.

## What it does

Al Ahly targets players from feeder leagues (Super Lig, Eredivisie, Primeira Liga, Superliga, Belgian Pro League, Serie A Brazil, Primera Division, Scottish Premiership) and the Big 5. This is my own project, not a tool the club uses. It lets you:

- Find players by position, age, league, and budget
- Profile any player with radar charts, percentile stats, and market value context
- Find the 8 most statistically similar players for any target
- Identify Al Ahly squad gaps and get position-specific recommendations
- Manage a 10-player shortlist with comparison tables
- Find affordable replacements for existing squad members

---

## Does it find players who gain value?

I tested it like a club would. Using only what was known on 31 July 2025, `src/growth.py` ranks 1,253 players from their 2024/25 season, then checks their Transfermarkt value about six months later.

| Shortlist | Players | Rose 20% or more | Median change |
|---|---|---|---|
| All players | 1,253 | 18% | down 6.7% |
| ScoutEdge's old "Undervalued" label | 512 | 18% | down 6.7% |
| Highest scouting score | 125 | 20% | down 3.6% |
| Youngest | 125 | 38% | 0.0% |
| Age, price, momentum and league | 125 | 50% | up 15.4% |
| **Growth model** (adds minutes and scouting score) | **125** | **51%** (95% interval 42 to 60%) | **up 20.0%** |

**What I learned**

- The old "Undervalued" label only meant "cheap", and did no better than chance. It is now called "Low price".
- The growth model's picks were nearly 3 times as likely to rise 20% or more as the average player.
- Most of the signal is age, price and momentum. The scouting score's extra gain (1.6 points, 95% interval from 4 points worse to 10 better) is too small to prove with one season.

**Limits:** one season; players without a valuation in both periods are left out; Transfermarkt values are estimates, not fees; predictions are tested on players the model did not see, but not on another year.

```bash
python src/growth.py   # reproduces the table from data/validation/
```

---

## Data coverage

| Metric | Value |
|---|---|
| Players | 3,025 (deduplicated from 3,090 raw records) |
| Leagues | 13 |
| Seasons | 2024–25 |
| Market value coverage | 90.3% (real + estimated) |
| Real Transfermarkt MVs | 63.5% (ID-matched, no name fuzzy matching) |

**Leagues covered:**
- Target: Super Lig · Eredivisie · Primeira Liga · Superliga · Belgian Pro League · Serie A (Brazil) · Primera Division · Scottish Premiership
- Big 5: Premier League · La Liga · Bundesliga · Serie A · Ligue 1

---

## App tabs

| Tab | What it shows |
|---|---|
| Squad Intelligence | Al Ahly squad overview, age distribution, contract alerts, position gaps |
| Player Discovery | Filterable table — position, league, age, budget, contract, MV data type |
| Player Profile | Radar chart, percentile stats, similar players, comparison vs Al Ahly equivalent |
| Shortlist | Side-by-side comparison of up to 10 saved players |
| Replacement Finder | Budget-constrained replacement search for any player |
| Market Intelligence | Value vs performance scatter, best scores under €3m |

---

## What is typed in

- **Al Ahly squad file:** last edited on 9 June 2026. Its source was not recorded. The goals, assists and minutes in it are estimates, not official figures.
- **Starting XI:** my example lineup, not an official team sheet.
- **League weights:** each score is multiplied by a league weight, from 1.00 for the Big 5 down to 0.72 for the Danish Superliga and the Scottish Premiership. The weights are my own judgement, not taken from data. They are in `src/config.py`.

---

## Market value approach

Players without Transfermarkt data show an estimated MV (`~€Xm est.`) derived from the median value of peers in the same position group, league tier, and age bucket. This keeps the table useful without misrepresenting unknown values.

ID-based matching pipeline: `FBref player name → fbref_id (8-char hex) → tm_player_id → market_value_m`. No fuzzy name matching.

---

## Tech stack

- **Backend / data:** Python, pandas, scikit-learn, numpy
- **Similarity engine:** cosine similarity on per-position feature sets, position-filtered
- **UI:** Plotly Dash + Dash Bootstrap Components
- **Data sources:** FBref (stats), Transfermarkt via Kaggle (market values + contracts)
- **Deployment:** Railway, gunicorn

---

## Local setup

```bash
git clone https://github.com/AhmedTarek104/scoutedge-v2.git
cd scoutedge-v2
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:8050
```

The app auto-builds the similarity matrices on first run if the cache doesn't exist (~30 seconds).

---

## Repository structure

```
app.py                  # Dash application (single file)
Procfile                # Railway / gunicorn entrypoint
requirements.txt
src/
  config.py             # League tiers, position maps, scouting weights
  load_data.py          # Data pipeline: FBref + Transfermarkt ID join
  features.py           # Scouting score computation, age-adjusted scoring
  similarity.py         # Cosine similarity engine, position filtering
  squad_analysis.py     # Al Ahly squad gap detection
  growth.py             # Test of which picks gained value
data/
  al_ahly_squad.csv     # Al Ahly squad list, see "What is typed in"
  validation/           # Test data and results
  final/
    players_final.csv   # 3,090 raw records → 3,025 after dedup, 69 features
```
