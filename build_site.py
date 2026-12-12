"""Turn dst_projections.csv into a web page at site/index.html."""
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
N=dict(ARI="Cardinals",ATL="Falcons",BAL="Ravens",BUF="Bills",CAR="Panthers",CHI="Bears",CIN="Bengals",CLE="Browns",DAL="Cowboys",DEN="Broncos",DET="Lions",GB="Packers",HOU="Texans",IND="Colts",JAX="Jaguars",KC="Chiefs",LA="Rams",LAC="Chargers",LV="Raiders",MIA="Dolphins",MIN="Vikings",NE="Patriots",NO="Saints",NYG="Giants",NYJ="Jets",PHI="Eagles",PIT="Steelers",SEA="Seahawks",SF="49ers",TB="Buccaneers",TEN="Titans",WAS="Commanders")

CSS = """<style>
/* one ranked list, projection is the loudest figure */
:root{--bg:#f3f6f4;--fg:#15211b;--mut:#56665d;--line:#d5ded8;--acc:#1f7a4d}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f1713;--fg:#e6efe9;--mut:#93a59a;--line:#27352d;--acc:#4fc58a;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f1713;--fg:#e6efe9;--mut:#93a59a;--line:#27352d;--acc:#4fc58a;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.45 Inter,system-ui,sans-serif}
main{max-width:720px;margin:auto;padding-block:32px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font:700 40px/1 "Barlow Condensed",sans-serif;margin:0 0 8px}
p{color:var(--mut);margin:0 0 16px}
ol{list-style:none;padding:0;margin:16px 0}
li{display:grid;grid-template-columns:28px minmax(0,1fr) 58px 72px 58px;gap:8px;align-items:center;padding:10px 0;border-top:1px solid var(--line);font-variant-numeric:tabular-nums}
.rk,.who span,.lbl,label{color:var(--mut);font-size:12px}
.who strong,.who span,.lbl{display:block}
.proj b{font:700 26px/1 "Barlow Condensed",sans-serif;display:block}
.proj i{display:block;height:4px;background:var(--acc);margin-top:4px}
label{display:flex;gap:4px;align-items:center}
li.taken>:not(label){opacity:.35}
.hide li.taken{display:none}
</style>"""

SCRIPT = """<script>
let taken=[];try{taken=JSON.parse(localStorage.getItem(KEY))||[]}catch(e){}
document.querySelectorAll("li input").forEach(c=>{const li=c.closest("li");c.checked=taken.includes(c.dataset.t);li.classList.toggle("taken",c.checked);
c.onchange=()=>{li.classList.toggle("taken",c.checked);taken=[...document.querySelectorAll("li input:checked")].map(x=>x.dataset.t);try{localStorage.setItem(KEY,JSON.stringify(taken))}catch(e){}}});
document.getElementById("hide").onchange=e=>document.querySelector("ol").classList.toggle("hide",e.target.checked);
</script>"""

# stops with an error if there is no new CSV, so the old page stays online
rows = pd.read_csv("dst_projections.csv")
season, week = int(rows.season.iloc[0]), int(rows.week.iloc[0])
games = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else GAMES_URL)
games = games[(games.season == season) & (games.week == week)]
kickoff = {}
for g in games.itertuples():
    hour, minute = map(int, g.gametime.split(":"))
    text = f"{g.weekday[:3]} {(hour - 1) % 12 + 1}:{minute:02d} ET"
    kickoff[g.home_team] = kickoff[g.away_team] = text

top = max(rows.projection.max(), 1)
items = ""
for rank, r in enumerate(rows.itertuples(), 1):
    t = r.team
    at = "vs" if r.home == 1 else "at"
    width = max(r.projection, 0) / top * 100
    items += (
        f'<li><span class="rk">{rank}</span><div class="who"><strong>{N.get(t, t)}</strong>'
        f'<span>{at} {N.get(r.opp, r.opp)} \u00b7 {kickoff.get(t, "")}</span></div>'
        f'<div><span class="lbl">Opp. pts</span>{r.implied_opp:g}</div>'
        f'<div class="proj"><b>{r.projection:.1f}</b><i style="width:{width:.0f}%"></i></div>'
        f'<label><input type="checkbox" data-t="{t}">Taken</label></li>\n')

now = datetime.now(ZoneInfo("America/New_York"))
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Defense streaming board</title>
{CSS}
</head><body><main>
<h1>Week {week} defense rankings</h1>
<p>Projected D/ST points, based upon defensive trends, offensive trends, and vegas point projections. Updated {now:%A, %B} {now.day}, {now.year}.
"Opp. pts" is how many points the betting line expects the opponent to score.</p>
<label><input type="checkbox" id="hide">Hide taken defenses</label>
<ol>
{items}</ol>
<p>These are model estimates and single games vary widely.
Check injuries and starting quarterbacks before kickoff.</p>
</main>
<script>const KEY = "taken-{season}-{week}";</script>
{SCRIPT}
</body></html>"""

Path("site").mkdir(exist_ok=True)
Path("site/index.html").write_text(page, encoding="utf-8")
print("Wrote site/index.html")
