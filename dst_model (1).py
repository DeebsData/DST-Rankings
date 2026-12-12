"""Project weekly ESPN D/ST fantasy points from free nflverse data.

Needs: pip install pandas numpy scikit-learn
Run:   python dst_model.py
"""
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASONS = range(2021, 2027)
TEST_SEASON = 2025
WINDOW = 8  # number of previous games averaged

PBP_URL = ("https://github.com/nflverse/nflverse-data/releases/download/"
           "pbp/play_by_play_{}.csv.gz")
GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"

# ESPN default scoring. Check these against your league's settings page.
EVENT_PTS = {"sacks": 1, "ints": 2, "fum_rec": 2, "safeties": 2, "blocks": 2, "tds": 6}
# (upper limit, fantasy points)
PA_TIERS = [(0, 5), (6, 4), (13, 3), (17, 1), (27, 0), (34, -1), (45, -3), (999, -5)]
YA_TIERS = [(99, 5), (199, 3), (299, 2), (349, 0), (399, -1),
            (449, -3), (499, -5), (549, -6), (9999, -7)]

# home stadium latitude, longitude
STADIUMS = {
    "ARI": (33.53, -112.26), "ATL": (33.76, -84.40), "BAL": (39.28, -76.62),
    "BUF": (42.77, -78.79), "CAR": (35.23, -80.85), "CHI": (41.86, -87.62),
    "CIN": (39.10, -84.52), "CLE": (41.51, -81.70), "DAL": (32.75, -97.09),
    "DEN": (39.74, -105.02), "DET": (42.34, -83.05), "GB": (44.50, -88.06),
    "HOU": (29.68, -95.41), "IND": (39.76, -86.16), "JAX": (30.32, -81.64),
    "KC": (39.05, -94.48), "LA": (33.95, -118.34), "LAC": (33.95, -118.34),
    "LV": (36.09, -115.18), "MIA": (25.96, -80.24), "MIN": (44.97, -93.26),
    "NE": (42.09, -71.26), "NO": (29.95, -90.08), "NYG": (40.81, -74.07),
    "NYJ": (40.81, -74.07), "PHI": (39.90, -75.17), "PIT": (40.45, -80.02),
    "SEA": (47.60, -122.33), "SF": (37.40, -121.97), "TB": (27.98, -82.50),
    "TEN": (36.17, -86.77), "WAS": (38.91, -76.86),
}
RETRACTABLE = {"ARI", "ATL", "DAL", "HOU", "IND"}  # assumed closed if not listed
FORECAST_URL = ("https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}"
                "&hourly=temperature_2m,wind_speed_10m&temperature_unit=fahrenheit"
                "&wind_speed_unit=mph&timezone=America%2FNew_York&forecast_days=16")
WEATHER = ["temp", "wind", "indoors"]

PBP_COLS = ["game_id", "season_type", "posteam", "defteam", "play_type", "yards_gained",
            "two_point_attempt", "sack", "interception", "fumble_lost",
            "fumbled_1_team", "fumble_recovery_1_team", "safety", "punt_blocked",
            "field_goal_result", "extra_point_result", "touchdown", "td_team"]


def tier(value, tiers):
    return next(points for limit, points in tiers if value <= limit)


def add_weather(games):
    """Fill temp and wind: recorded values for past games, a forecast for next week."""
    g = games.copy()
    g["indoors"] = (g.roof.isin(["dome", "closed"])
                    | (g.roof.isna() & g.home_team.isin(RETRACTABLE))).astype(int)
    unplayed = g[g.home_score.isna() & (g.game_type == "REG") & g.season.isin(SEASONS)]
    if not unplayed.empty:
        first = unplayed.sort_values(["season", "week"]).iloc[0]
        unplayed = unplayed[(unplayed.season == first.season) & (unplayed.week == first.week)]
    for i, game in unplayed.iterrows():
        # neutral-site games are played away from the listed home stadium
        if game.indoors or game.location == "Neutral":
            continue
        try:
            url = FORECAST_URL.format(*STADIUMS[game.home_team])
            with urlopen(url, timeout=20) as response:
                hourly = json.load(response)["hourly"]
            hour = hourly["time"].index(f"{game.gameday}T{game.gametime[:2]}:00")
            g.loc[i, "temp"] = hourly["temperature_2m"][hour]
            g.loc[i, "wind"] = hourly["wind_speed_10m"][hour]
        except Exception as error:
            print(f"No forecast for {game.away_team} at {game.home_team}: {error}")
    # indoors gets mild, still air; anything still missing gets typical values
    g.loc[g.indoors == 1, "temp"] = 70
    g.loc[g.indoors == 1, "wind"] = 0
    g["temp"] = g.temp.fillna(60)
    g["wind"] = g.wind.fillna(8)
    return g


def team_game_stats(pbp):
    """One row per team per game: what that team's D/ST did, and yards it allowed."""
    p = pbp[pbp.season_type == "REG"]
    scrimmage = p.play_type.isin(["run", "pass", "qb_kneel", "qb_spike"])
    special = p.play_type.isin(["kickoff", "punt", "field_goal", "extra_point"])

    def count(mask, team_col):
        return p[mask].groupby(["game_id", team_col]).size().rename_axis(["game_id", "team"])

    blocked = ((p.punt_blocked == 1) | (p.field_goal_result == "blocked")
               | (p.extra_point_result == "blocked"))
    return_td = (p.touchdown == 1) & (special | (p.td_team != p.posteam))
    real = p.two_point_attempt != 1

    stats = {
        "sacks": count((p.sack == 1) & real, "defteam"),
        "ints": count((p.interception == 1) & real, "defteam"),
        "fum_rec": count((p.fumble_lost == 1) & real
                         & (p.fumble_recovery_1_team != p.fumbled_1_team),
                         "fumble_recovery_1_team"),
        "safeties": count(p.safety == 1, "defteam"),
        "blocks": count(blocked, "defteam"),
        "tds": count(return_td, "td_team"),
        # TDs scored by a defense on a normal play don't count against the other D/ST
        "def_tds": count((p.touchdown == 1) & scrimmage & (p.td_team == p.defteam), "td_team"),
        "yards_allowed": p[scrimmage & real].groupby(["game_id", "defteam"])
                          .yards_gained.sum().rename_axis(["game_id", "team"]),
    }
    return pd.DataFrame(stats).fillna(0).reset_index()


def build_table(games, stats):
    g = games[(games.game_type == "REG") & games.season.isin(SEASONS)]
    sides = []
    for side, other, sign in [("home", "away", 1), ("away", "home", -1)]:
        s = g[["game_id", "season", "week"] + WEATHER].copy()
        s["team"], s["opp"] = g[f"{side}_team"], g[f"{other}_team"]
        s["team_score"], s["opp_score"] = g[f"{side}_score"], g[f"{other}_score"]
        s["home"] = int(side == "home")
        # positive spread_line means the home team is favored
        s["implied_opp"] = (g.total_line - sign * g.spread_line) / 2
        s["spread"] = sign * g.spread_line
        sides.append(s)
    t = pd.concat(sides).merge(stats, on=["game_id", "team"], how="left")

    # keep completed games plus the next week still to be played
    played = t.team_score.notna() & t.yards_allowed.notna()
    missing = t.team_score.isna()
    if missing.any():
        nxt = t[missing][["season", "week"]].sort_values(["season", "week"]).iloc[0]
        upcoming = missing & (t.season == nxt.season) & (t.week == nxt.week)
    else:
        upcoming = missing
    t = t[played | upcoming].copy()

    opp_def_tds = t[["game_id", "team", "def_tds"]].rename(
        columns={"team": "opp", "def_tds": "opp_def_tds"})
    t = t.merge(opp_def_tds, on=["game_id", "opp"], how="left")
    done = t.team_score.notna()
    t["points_allowed"] = t.opp_score - 6 * t.opp_def_tds
    t["fpts"] = sum(t[k] * v for k, v in EVENT_PTS.items())
    t.loc[done, "fpts"] += (t[done].points_allowed.map(lambda x: tier(x, PA_TIERS))
                            + t[done].yards_allowed.map(lambda x: tier(x, YA_TIERS)))
    t.loc[~done, "fpts"] = np.nan
    return t.sort_values(["season", "week"]).reset_index(drop=True)


def add_features(t):
    # What each offense gave up to the D/ST it faced
    off = t[["game_id", "opp", "sacks", "ints", "fum_rec", "fpts",
             "yards_allowed", "team_score"]].copy()
    off.columns = ["game_id", "team", "off_sacked", "off_ints", "off_fumbles",
                   "off_dst_pts_given", "off_yards", "_unused"]
    t = t.merge(off.drop(columns="_unused"), on=["game_id", "team"], how="left")

    def rolling(col):  # previous games only, so no peeking at the result
        return t.groupby("team")[col].transform(
            lambda s: s.shift().rolling(WINDOW, min_periods=3).mean())

    d_cols = ["fpts", "sacks", "ints", "fum_rec", "points_allowed", "yards_allowed"]
    for c in d_cols:
        t["d_" + c] = rolling(c)
    o_cols = ["off_sacked", "off_ints", "off_fumbles", "off_dst_pts_given",
              "off_yards", "team_score"]
    for c in o_cols:
        t["own_" + c] = rolling(c)

    # attach the opponent's offensive form to each defense's row
    opp = t[["game_id", "team"] + ["own_" + c for c in o_cols]].rename(
        columns={"team": "opp", **{"own_" + c: "opp_" + c for c in o_cols}})
    t = t.merge(opp, on=["game_id", "opp"], how="left")

    features = (["home", "spread", "implied_opp"] + ["d_" + c for c in d_cols]
                + ["opp_" + c for c in o_cols] + WEATHER)
    return t, features


def main(games, pbp):
    games = add_weather(games)
    t, features = add_features(build_table(games, team_game_stats(pbp)))
    t = t.dropna(subset=features)
    done = t[t.fpts.notna()]
    train, test = done[done.season < TEST_SEASON], done[done.season == TEST_SEASON].copy()

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 30)))
    boost = GradientBoostingRegressor(n_estimators=150, max_depth=2,
                                      learning_rate=0.02, random_state=0)
    preds = {}
    for name, model in [("ridge", ridge), ("boosting", boost)]:
        preds[name] = model.fit(train[features], train.fpts).predict(test[features])

    def weekly_rank_corr(values):
        d = test.assign(p=values)
        return d.groupby("week")[["p", "fpts"]].apply(
            lambda w: w.p.rank().corr(w.fpts.rank())).mean()

    print(f"\nTest on {TEST_SEASON} (higher rank corr and lower MAE are better)")
    for name, p in preds.items():
        print(f"  {name:9s} MAE {np.abs(p - test.fpts).mean():.2f}  "
              f"rank corr {weekly_rank_corr(p):.3f}")
    calm = [f for f in features if f not in WEATHER]
    without = ridge.fit(train[calm], train.fpts).predict(test[calm])
    print(f"  ridge without weather  MAE {np.abs(without - test.fpts).mean():.2f}  "
          f"rank corr {weekly_rank_corr(without):.3f}")
    avg = np.full(len(test), train.fpts.mean())
    print(f"  average   MAE {np.abs(avg - test.fpts).mean():.2f}")
    print(f"  Vegas only          rank corr {weekly_rank_corr(-test.implied_opp):.3f}")

    nxt = t[t.fpts.isna()].copy()
    if nxt.empty:
        print("\nNo upcoming games with betting lines.")
        return
    ridge.fit(done[features], done.fpts)
    nxt["projection"] = ridge.predict(nxt[features]).round(1)
    out = nxt[["team", "opp", "home", "implied_opp", "projection", "season", "week",
               "temp", "wind", "indoors"]].sort_values(
        "projection", ascending=False)
    print(f"\nProjections: {int(nxt.season.iloc[0])} week {int(nxt.week.iloc[0])}")
    print(out.to_string(index=False))
    out.to_csv("dst_projections.csv", index=False)


if __name__ == "__main__":
    games = pd.read_csv(GAMES_URL)
    pbp = []
    for year in SEASONS:
        print("Downloading", year)
        pbp.append(pd.read_csv(PBP_URL.format(year), usecols=PBP_COLS, low_memory=False))
    main(games, pd.concat(pbp, ignore_index=True))
