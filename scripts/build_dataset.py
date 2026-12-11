"""Build the College-to-NBA dataset from the raw scraped JSON.

Inputs (data/raw/, produced by the scrapers in scraping/):
  bbref_draft.json    {draft_year: [ {pick, team, player, bbref, college, nba_g}, ... ]}
  bbref_players.json  {bbref_href: {birth, ht:[height, weight_lb], pos, cbb:[urls], seasons:[[year_id, age, team, comp, games, mp_per_g], ...]}}
  cbb_players.json    {cbb_path: {meta, tabs:{players_per_game:[...], players_per_min:[...], players_advanced:[...], ...}}}
  cbb_ratings.json    {season_end_year: [ {school_name, school_name_href, conf_abbr, sos, srs, ...}, ... ]}

Output (data/processed/):
  dataset.csv  one row per drafted college player, 2010-2023 draft classes
  train.csv    draft classes 2010-2020
  test.csv     draft classes 2021-2023 (held out; use once at the end)

Label: made_3rd_season = 1 if the player appeared in >= 10 NBA regular-season games
in his third season after the draft (season ending in draft_year + 3), else 0.
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Actual draft-night dates (used for age on draft night).
DRAFT_DATES = {
    2010: date(2010, 6, 24), 2011: date(2011, 6, 23), 2012: date(2012, 6, 28),
    2013: date(2013, 6, 27), 2014: date(2014, 6, 26), 2015: date(2015, 6, 25),
    2016: date(2016, 6, 23), 2017: date(2017, 6, 22), 2018: date(2018, 6, 21),
    2019: date(2019, 6, 20), 2020: date(2020, 11, 18), 2021: date(2021, 7, 29),
    2022: date(2022, 6, 23), 2023: date(2023, 6, 22),
}
TEST_YEARS = {2021, 2022, 2023}
MIN_GAMES = 10


def load(name):
    with open(RAW / name) as f:
        return json.load(f)


def season_id(end_year):
    return f"{end_year - 1}-{end_year % 100:02d}"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def height_in(s):
    m = re.match(r"(\d+)-(\d+)", s or "")
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def nba_games(seasons, end_year):
    """Regular-season NBA games in the season ending end_year.
    The first row for a season is the combined (TOT/2TM) row for traded players."""
    sid = season_id(end_year)
    for yid, _age, team, comp, g, _mp in seasons:
        if yid == sid and comp == "NBA" and g not in (None, ""):
            return int(g)
    return 0


def school_slug(href):
    m = re.search(r"/cbb/schools/([^/]+)/", href or "")
    return m.group(1) if m else None


def college_rows(tabs, name):
    rows = (tabs or {}).get(name) or []
    return [r for r in rows if re.match(r"\d{4}-\d{2}", r.get("year_id", ""))]


def main():
    draft = load("bbref_draft.json")
    players = load("bbref_players.json")
    cbb = load("cbb_players.json")
    ratings = load("cbb_ratings.json")

    # (season_end_year, school_slug) -> rating row
    rating_idx = {}
    for yr, rows in ratings.items():
        for r in rows:
            s = school_slug(r.get("school_name_href"))
            if s:
                rating_idx[(int(yr), s)] = r

    out, problems = [], []
    for yr, rows in draft.items():
        dy = int(yr)
        for d in rows:
            if not d.get("college") or not d.get("bbref") or not isinstance(d.get("pick"), int):
                continue
            p = players.get(d["bbref"])
            if p is None:
                problems.append((dy, d["player"], "no bbref player page"))
                continue
            rec = {
                "draft_year": dy, "pick": d["pick"], "round": 1 if d["pick"] <= 30 else 2,
                "player": d["player"], "nba_team": d["team"], "college": d["college"],
                "bbref_id": d["bbref"].split("/")[-1].replace(".html", ""),
                "split": "test" if dy in TEST_YEARS else "train",
            }
            # ---- label + NBA outcomes ----
            seasons = p.get("seasons", [])
            for k in (1, 2, 3):
                rec[f"nba_g_season{k}"] = nba_games(seasons, dy + k)
            rec["made_3rd_season"] = int(rec["nba_g_season3"] >= MIN_GAMES)
            # ---- bio ----
            ht = p.get("ht") or []
            rec["height_in"] = height_in(ht[0]) if ht else np.nan
            rec["weight_lb"] = num(ht[1]) if len(ht) > 1 else np.nan
            if p.get("birth"):
                b = date.fromisoformat(p["birth"])
                rec["age_draft"] = round((DRAFT_DATES[dy] - b).days / 365.25, 2)
            else:
                rec["age_draft"] = np.nan
            # ---- college ----
            url = next((u for u in p.get("cbb", [])), None)
            key = "/cbb/players/" + url.split("/cbb/players/")[1] if url else None
            c = cbb.get(key) if key else None
            if not c or "tabs" not in c:
                problems.append((dy, d["player"], f"no college page ({key})"))
                rec["has_college_stats"] = 0
                out.append(rec)
                continue
            rec["has_college_stats"] = 1
            rec["cbb_id"] = key.split("/")[-1].replace(".html", "")
            meta = c.get("meta", "")
            m = re.search(r"RSCI Top 100: (\d+)", meta)
            rec["rsci_rank"] = int(m.group(1)) if m else np.nan  # NaN = unranked recruit
            m = re.search(r"Draft: .*?(\d{4}) NBA draft", meta)
            rec["cbb_draft_year_check"] = int(m.group(1)) if m else np.nan

            pg = college_rows(c["tabs"], "players_per_game")
            pm = college_rows(c["tabs"], "players_per_min")
            adv = college_rows(c["tabs"], "players_advanced")
            tot = college_rows(c["tabs"], "players_totals")
            if not pg:
                problems.append((dy, d["player"], "empty college tables"))
                out.append(rec)
                continue
            last = pg[-1]
            rec["college_seasons"] = len({r["year_id"] for r in pg})
            rec["conf"] = last.get("conf_abbr")
            rec["class"] = last.get("class")
            rec["pos"] = last.get("pos")
            rec["games"] = num(last.get("games"))
            rec["games_started"] = num(last.get("games_started"))
            rec["mp_per_g"] = num(last.get("mp_per_g"))
            for f in ("fg_pct", "fg3_pct", "ft_pct", "efg_pct", "fg3a_per_g", "fta_per_g"):
                rec[f] = num(last.get(f))
            # per-40 minutes, final season
            if pm:
                lm = pm[-1]
                for f in ("pts", "trb", "orb", "drb", "ast", "stl", "blk", "tov", "pf", "fga", "fg3a", "fta"):
                    rec[f"{f}_per40"] = num(lm.get(f"{f}_per_min"))
            # advanced, final season
            if adv:
                la = adv[-1]
                for f in ("per", "ts_pct", "usg_pct", "ast_pct", "trb_pct", "stl_pct", "blk_pct",
                          "tov_pct", "ws_per_40", "obpm", "dbpm", "bpm", "fg3a_per_fga_pct", "fta_per_fga_pct"):
                    rec[f] = num(la.get(f))
            # career per-40 from totals
            if tot:
                mp = sum(num(r.get("mp")) for r in tot if not np.isnan(num(r.get("mp"))))
                rec["career_mp"] = mp
                for f in ("pts", "trb", "ast", "stl", "blk", "tov"):
                    v = sum(num(r.get(f)) for r in tot if not np.isnan(num(r.get(f))))
                    rec[f"career_{f}_per40"] = 40 * v / mp if mp else np.nan
            # strength of schedule: final season, and minutes-weighted over career
            end = int(last["year_id"][:4]) + 1
            r = rating_idx.get((end, school_slug(last.get("team_name_abbr_href"))))
            rec["sos"] = num(r["sos"]) if r else np.nan
            rec["team_srs"] = num(r["srs"]) if r else np.nan
            rec["team_win_pct"] = (num(r["wins"]) / (num(r["wins"]) + num(r["losses"]))) if r else np.nan
            w = s = 0.0
            for row in (tot or pg):
                rr = rating_idx.get((int(row["year_id"][:4]) + 1, school_slug(row.get("team_name_abbr_href"))))
                mins = num(row.get("mp")) if tot else num(row.get("mp_per_g")) * num(row.get("games"))
                if rr and not np.isnan(mins) and not np.isnan(num(rr["sos"])):
                    w += mins
                    s += mins * num(rr["sos"])
            rec["career_sos"] = s / w if w else np.nan
            if not r:
                problems.append((dy, d["player"], f"no SOS match for {last.get('team_name_abbr_href')}"))
            out.append(rec)

    df = pd.DataFrame(out).sort_values(["draft_year", "pick"]).reset_index(drop=True)
    bad = df[df["cbb_draft_year_check"].notna() & (df["cbb_draft_year_check"] != df["draft_year"])]
    for _, b in bad.iterrows():
        problems.append((b.draft_year, b.player, f"college page says drafted {int(b.cbb_draft_year_check)}"))

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "dataset.csv", index=False)
    df[df.split == "train"].to_csv(OUT / "train.csv", index=False)
    df[df.split == "test"].to_csv(OUT / "test.csv", index=False)
    pd.DataFrame(problems, columns=["draft_year", "player", "issue"]).to_csv(OUT / "build_issues.csv", index=False)

    print(f"rows: {len(df)}  (train {sum(df.split == 'train')}, test {sum(df.split == 'test')})")
    print("base rate of made_3rd_season by split:")
    print(df.groupby("split")["made_3rd_season"].agg(["mean", "count"]))
    print("by draft year:")
    print(df.groupby("draft_year")["made_3rd_season"].agg(["mean", "count"]))
    print(f"issues logged: {len(problems)} -> data/processed/build_issues.csv")


if __name__ == "__main__":
    sys.exit(main())
