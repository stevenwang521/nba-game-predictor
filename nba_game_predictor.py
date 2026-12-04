import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
from sklearn.dummy import DummyClassifier
from nba_api.stats.endpoints import leaguegamefinder, ScoreboardV3
from nba_api.stats.static import teams
import os
from datetime import date

SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
SEASON_IDS = ["22018", "22019", "22020", "22021", "22022", "22023", "22024", "22025"]
COLS = ["FG_PCT", "FG3_PCT", "TOV", "AST", "O_RATING", "D_RATING", "WIN"]
FEATURES = ["FG_PCT_AVG_HOME", "FG3_PCT_AVG_HOME", "TOV_AVG_HOME", "AST_AVG_HOME", "O_RATING_AVG_HOME", "D_RATING_AVG_HOME", "WIN_AVG_HOME",
            "FG_PCT_AVG_AWAY", "FG3_PCT_AVG_AWAY", "TOV_AVG_AWAY", "AST_AVG_AWAY", "O_RATING_AVG_AWAY", "D_RATING_AVG_AWAY", "WIN_AVG_AWAY"]

def current_season(today):
    start = today.year if today.month >= 10 else today.year - 1
    return f"{start}-{str(start + 1)[2:]}"

def fetch_games(seasons):
    frames = []

    for season in seasons:
        data = leaguegamefinder.LeagueGameFinder(league_id_nullable="00",
                                                 season_nullable=season,
                                                 season_type_nullable="Regular Season")
        frames.append(data.get_data_frames()[0])

    df = pd.concat(frames, ignore_index=True)
    nba_ids = {t["id"] for t in teams.get_teams()}

    return df[df["TEAM_ID"].isin(nba_ids) & df["WL"].notna()]

def add_stats(df):
    df["POS"] = df["FGA"] + 0.44 * df["FTA"] - df["OREB"] + df["TOV"]
    df["OPP_PTS"] = df["PTS"] - df["PLUS_MINUS"]
    df["OPP_POS"] = df.groupby("GAME_ID")["POS"].transform("sum") - df["POS"]
    df["O_RATING"] = df["PTS"] / df["POS"] * 100
    df["D_RATING"] = df["OPP_PTS"] / df["OPP_POS"] * 100
    df["WIN"] = (df["WL"] == "W").astype(int)
    df["IS_HOME"] = df["MATCHUP"].str.contains("vs.").astype(int)

    return df

def add_rolling(df):
    df = df.sort_values(["TEAM_ID", "GAME_DATE"])
    grouped = df.groupby(["TEAM_ID", "SEASON_ID"])

    for col in COLS:
        df[f"{col}_AVG"] = grouped[col].transform(lambda p: p.shift(1).rolling(10, min_periods=1).mean())

    return df.dropna()

def build_matchups(df):
    avg_cols = [f"{col}_AVG" for col in COLS]

    home = df.loc[df["IS_HOME"] == 1, ["GAME_ID", "GAME_DATE", "SEASON_ID", "WIN"] + avg_cols]
    away = df.loc[df["IS_HOME"] == 0, ["GAME_ID"] + avg_cols]

    home = home.rename(columns={col: f"{col}_HOME" for col in avg_cols})
    away = away.rename(columns={col: f"{col}_AWAY" for col in avg_cols})

    games = home.merge(away, on="GAME_ID").rename(columns={"WIN": "HOME_WIN"})
    return games.dropna().sort_values(["GAME_DATE", "GAME_ID"])

def save_games(df):
    df.to_csv("games.csv", index=False)

def team_form(team_games):
    team_games = team_games.sort_values(["TEAM_ID", "GAME_DATE"])
    return team_games.groupby("TEAM_ID")[COLS].apply(lambda g: g.tail(10).mean())

def fetch_schedule(day):
    scoreboard = ScoreboardV3(game_date=day.isoformat()).nba_response.get_dict()["scoreboard"]["games"]

    return pd.DataFrame([{"HOME_ID": game["homeTeam"]["teamId"], "HOME": game["homeTeam"]["teamTricode"],
                          "AWAY_ID": game["awayTeam"]["teamId"], "AWAY": game["awayTeam"]["teamTricode"]}
                         for game in scoreboard])

def evaluate(games):
    train = games[games["SEASON_ID"].isin(SEASON_IDS[:-1])]
    test = games[games["SEASON_ID"] == SEASON_IDS[-1]]

    train_X = train[FEATURES]
    train_y = train["HOME_WIN"]
    test_X = test[FEATURES]
    test_y = test["HOME_WIN"]

    dummy = DummyClassifier(strategy="prior").fit(train_X, train_y)

    logisticRegression = make_pipeline(StandardScaler(), LogisticRegression(random_state=0))
    logisticRegression.fit(train_X, train_y)

    randomForest = RandomForestClassifier(max_depth=8, n_estimators=100, random_state=0)
    randomForest.fit(train_X, train_y)

    decisionTree = DecisionTreeClassifier(max_depth=4, random_state=0)
    decisionTree.fit(train_X, train_y)

    print("Logistic Regression Accuracy:", accuracy_score(test_y, logisticRegression.predict(test_X)))
    print("Random Forest Accuracy:", accuracy_score(test_y, randomForest.predict(test_X)))
    print("Decision Tree Accuracy:", accuracy_score(test_y, decisionTree.predict(test_X)))
    print("Accuracy if you always pick the home team:", test_y.mean())
    print("Logistic Regression log loss:", log_loss(test_y, logisticRegression.predict_proba(test_X)))
    print("Random Forest log loss:", log_loss(test_y, randomForest.predict_proba(test_X)))
    print("Decision Tree log loss:", log_loss(test_y, decisionTree.predict_proba(test_X)))
    print("Home team win rate log loss:", log_loss(test_y, dummy.predict_proba(test_X)))

def predict_today(games):
    today = date.today()
    season = current_season(today)

    current = add_stats(fetch_games([season]))
    current = current[current["GAME_DATE"] < today.isoformat()]
    current_matchups = build_matchups(add_rolling(current.copy()))

    all_games = pd.concat([games, current_matchups], ignore_index=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=0))
    model.fit(all_games[FEATURES], all_games["HOME_WIN"])

    schedule = fetch_schedule(today)
    if schedule.empty:
        print("\nNo games today.")
        return

    form = team_form(current)
    home_form = form.add_suffix("_AVG_HOME").reindex(schedule["HOME_ID"]).reset_index(drop=True)
    away_form = form.add_suffix("_AVG_AWAY").reindex(schedule["AWAY_ID"]).reset_index(drop=True)
    X = pd.concat([home_form, away_form], axis=1)[FEATURES]

    has_form = X.notna().all(axis=1)
    schedule["HOME_WIN_PROB"] = float("nan")
    schedule.loc[has_form, "HOME_WIN_PROB"] = model.predict_proba(X[has_form])[:, 1]

    print(f"\nPredictions for {today}:")
    for _, game in schedule.iterrows():
        if pd.isna(game["HOME_WIN_PROB"]):
            print(f"{game['AWAY']} @ {game['HOME']}: not enough games played yet")
            continue
        p = game["HOME_WIN_PROB"]
        pick, conf = (game["HOME"], p) if p >= 0.5 else (game["AWAY"], 1 - p)
        print(f"{game['AWAY']} @ {game['HOME']}: {pick} wins ({conf:.2%})")

def main():
    if not os.path.exists("games.csv") or not set(FEATURES) <= set(pd.read_csv("games.csv", nrows=0).columns):
        save_games(build_matchups(add_rolling(add_stats(fetch_games(SEASONS)))))
    games = pd.read_csv("games.csv", dtype={"SEASON_ID": str, "GAME_ID": str})

    evaluate(games)
    predict_today(games)

if __name__ == "__main__":
    main()
