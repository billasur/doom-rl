"""Rank the eight finalists on the common ten-seed composite."""


def rank_all(scores):
    if not scores:return []
    for row in scores:
        pct=[]
        for col in ("real_sum","real_combat_kd"):
            n=sum(r[col]<row[col] for r in scores)+.5*sum(r[col]==row[col] for r in scores)
            row[col+"_percentile"]=n/len(scores);pct.append(n/len(scores))
        row["real_combat_percentile_mean"]=sum(pct)/2
    return sorted(scores,key=lambda r:(-r["composite_score"],-r["real_sum"],-r["obsidian_mean"],r["run_id"],r["temperature"]))
