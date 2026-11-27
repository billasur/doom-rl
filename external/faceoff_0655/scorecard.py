from html import escape
from pathlib import Path
import json

here=Path(__file__).resolve().parent
r=json.loads((here/"final_comparison.json").read_text())
rows=r["comparisons"]
opponent=next(x for x in rows if x["run_id"]==r["opponent"])
def fmt(value):
    if value is None:
        return "Pending"
    if isinstance(value,float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return escape(str(value))
def table(headers,body):
    return "<div><table><thead><tr>"+''.join(f"<th>{escape(h)}</th>" for h in headers)+"</tr></thead><tbody>"+''.join(
        "<tr>"+''.join(f"<td>{v}</td>" for v in row)+"</tr>" for row in body)+"</tbody></table></div>"
def name(x):
    return "Sanskar" if x["run_id"]==r["control"] else x["run_id"]
html=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>06:55 DOOM face-off</title>
<style>body{margin:2rem auto;padding:0 1rem;max-width:125rem;color:#171e21;background:#fff;font:16px/1.5 system-ui,sans-serif}h1,h2{line-height:1.2}div{overflow-x:auto}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;margin:.5rem 0 2rem}th,td{padding:.45rem .65rem;text-align:right;white-space:nowrap;border-bottom:1px solid #dae1e3}th{background:#eef3f3}td:first-child,th:first-child{text-align:left}tbody tr:first-child{background:#f6f9f9}strong{color:#005c53}small{color:#425058}</style>
<h1>06:55 DOOM face-off</h1>''']
html.append("<p>27 November 2026, IST. Ten matched seeds per map, 37 maps and 370 episodes per policy. Each home checkpoint appears at its best composite temperature. Sanskar ran the shipped policy at 0.8.</p>")
html.append(table(["Policy","Temp","Composite","Real sum (13)","OBSIDIAN sum (12)","OBSIDIAN mean","T1 exits","T2 exits","T3 exits","T4 exits","T3 keys","Ordered unlock / 30","Unlock then exit","Real exits / 130","Real kills / deaths","All kills / deaths","Daytona p99 (ms)"],[
    [name(x),fmt(x["temperature"]),fmt(x["composite_score"]),fmt(x["real_sum"]),fmt(x["component_sums"]["obsidian"]),fmt(x["obsidian_mean"]),
     *map(fmt,x["tier_exits"]),fmt(x["t3_keys"]),fmt(x["postkey_unlock_episodes"]),fmt(x["postkey_unlock_exit_episodes"]),fmt(x["real_exits"]),
     f'{x["real_kills"]} / {x["real_deaths"]}',f'{x["all_kills"]} / {x["all_deaths"]}',fmt(x["daytona_p99_ms"])] for x in rows]))
html.append("<h2>Freedoom2 and scenario scores</h2><p>Each cell gives the mean proxy over ten seeds. Bold marks the highest score for each map.</p>")
maps=sorted(rows[0]["real_per_map"],key=lambda k:(not k.startswith("freedoom"),k))
def cells(k):
    scores=[x["real_per_map"][k] for x in rows]
    return [f"<strong>{fmt(x)}</strong>" if abs(x-max(scores))<1e-8 else fmt(x) for x in scores]
html.append(table(["Map",*map(name,rows)],[[k,*cells(k)] for k in maps]))
html.append("<h2>Real-map exits and head-to-head wins</h2><p>Each cell gives exits out of ten. Parentheses show Sanskar’s higher, tied, and lower scores on the same ten seeds against that policy.</p>")
def outcomes(k):
    result=[]
    for x in rows:
        v=x["real_map_outcomes"][k]
        counts=f' ({v["control_wins"]}/{v["ties"]}/{v["control_losses"]})' if x!=rows[0] else ""
        result.append(f'{v["exits"]}{counts}')
    return result
html.append(table(["Map",*map(name,rows)],[[k,*outcomes(k)] for k in maps]))
html.append("<h2>Paired differences against "+escape(r["opponent"])+"</h2><p>Positive values favor Sanskar. The survival row counts deaths avoided. Intervals resample the ten paired seeds and are descriptive across the multiple subsets examined.</p>")
stats=r["paired_differences"]
html.append(table(["Subset","Mean difference","95% paired interval","Wins","Ties","Losses"],[
    [escape(k),fmt(v["delta"]),f'{fmt(v["ci95"][0])} to {fmt(v["ci95"][1])}',fmt(v["wins"]),fmt(10-v["wins"]-v["losses"]),fmt(v["losses"])]
    for k,v in stats.items()]))
html.append("<p><small>Composite weights are 1× real, 1× OBSIDIAN, and 0.5×, 1×, 2×, 2.5× for Tiers 1–4. Each component is the sum of its per-map means. Daytona p99 uses the single-CPU competition validator on two_rooms.wad. Full numerical records are in <a href='final_comparison.json'>final_comparison.json</a>.</small></p></html>")
(here/"faceoff.html").write_text('\n'.join(html))
