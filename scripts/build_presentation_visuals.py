"""Build the presentation evidence from committed outputs. Run with --repo and --out.
No git operations, solver, downloads or changes to the study pipeline.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=Path.cwd())
parser.add_argument("--out", type=Path, default=Path("figures/presentation"))
args = parser.parse_args()
root, out = args.repo.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
result = root / "results"
summary = json.loads((result / "summary.json").read_text())
prov = summary["provenance"]
if prov["packages"]["scikit_learn"] != "1.8.0":
    raise ValueError("Use the reference ML outputs for these study-specific graphics.")
navy, teal, rust, muted, line = "#142E44", "#00766C", "#B44C26", "#455D70", "#D5E0E6"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":18, "text.color":navy,
                     "svg.hashsalt":"outages", "svg.fonttype":"path", "axes.unicode_minus":True})
manifest = []
def read(name):
    return pd.read_csv(result / (name + ".csv"))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def new():
    fig = plt.figure(figsize=(12, 5), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.set_axis_off()
    return fig, ax
def label(ax,x,y,s,sz=18,c=navy,ha="left",bold=False):
    return ax.text(x,y,s,ha=ha,va="center",fontsize=sz,color=c,
                   weight="bold" if bold else "normal")
def rule(ax,y):
    ax.plot([.23,11.77],[y,y],color=line,lw=1.1)
def save(fig, name, data, sources, alt):
    fig.canvas.draw()
    for t in fig.axes[0].texts:
        bbox = t.get_window_extent().transformed(fig.transFigure.inverted())
        if bbox.x0 < 0 or bbox.x1 > 1 or bbox.y0 < 0 or bbox.y1 > 1:
            raise ValueError(f"Clipped label in {name}: {t.get_text()}")
    fig.savefig(out/(name+".png"),dpi=200)
    fig.savefig(out/(name+".svg"),metadata={"Date":None})
    plt.close(fig)
    data.to_csv(out/(name+".csv"),index=False)
    files=[s if "/" in s else "results/"+s+".csv" for s in sources]
    manifest.append(dict(stem=name,alt=alt,source_sha256={s:sha(root/s) for s in files}))
def bars(name, data, sources, alt, foot, signed=False):
    fig,ax=new()
    n=len(data)
    mx = max(data.value.abs().max(),1)
    left = 5.35 if signed else 4.0
    scale = (4.75 if signed else 6.10) / mx
    if signed:
        left = min(left, 10.1 - mx*scale)
        ax.plot([left,left],[.8,4.7],color=line,lw=1.5)
    for i,(row,y) in enumerate(zip(data.itertuples(),np.linspace(4.1,1.35,n))):
        c=rust if row.value<0 else (teal if i==0 else navy)
        label(ax,.24,y,row.label,17,navy)
        width = row.value*scale
        ax.barh(y,width,left=left,height=.36,color=c)
        txt = f"{row.value:+.2f} pp" if signed else f"{row.value:.2f}%"
        label(ax,left+width+(.16 if width>=0 else -.12),y,txt,17,c,
              "left" if width>=0 else "right",True)
    rule(ax,.72)
    label(ax,.24,.34,foot,14,muted)
    save(fig,name,data,sources,alt)

w1,all4,rob = "First week only","All four weeks","Omit largest month"
labels = ["Week 1 history","All four weeks","Robust rule"]
ref = pd.read_csv(root/"data/reference/county_food_insecurity.csv",dtype={"fips":str})
assert ref.fips.is_unique and len(ref)==29
assert ref.above_state.equals(ref.food_pct.gt(ref.state_food_pct))
ids = sorted(ref.loc[ref.above_state,"fips"])
assert len(ids)==15
fig,ax=new()
for i,(state,name) in enumerate([("NH","New Hampshire"),("RI","Rhode Island"),("VT","Vermont")]):
    sub=ref[ref.state==state]
    n=int(sub.above_state.sum())
    y=4.13-i*1.24
    label(ax,.23,y,name,18,bold=True)
    for j in range(len(sub)):
        ax.scatter(3.56+j*.446,y,s=315,marker="o",edgecolors=teal if j<n else "#849CAB",
                   facecolors=teal if j<n else "white",lw=1.6)
    label(ax,11.69,y,f"{n} of {len(sub)}",18,teal,"right",True)
rule(ax,.82)
label(ax,.24,.39,"Each circle is one county. Filled circles mark rates above the state benchmark.",15,muted)
save(fig,"01_county_screen",ref[["fips","county","state","food_pct","state_food_pct","above_state"]],
     ["data/reference/county_food_insecurity.csv"],"15 of 29 counties qualified. Seven were in NH, one in RI and seven in VT.")

a=read("rolling_5yr_summary_abs").set_index("rule").loc[[w1,all4,rob]]
assert (a.n_scored==59).all() and (a.denominator_total==5434446.75).all()
tbl=pd.DataFrame({"label":labels,"value":a.pooled_coverage_pct.to_numpy()})
bars("02_annual_coverage",tbl,["rolling_5yr_summary_abs"],
     "Annual lists covered 45.08%, 40.25% and 33.85% of recorded Week 1 customer-hours, respectively.",
     "Annual selection  /  Three of 15 counties  /  59 scored months  /  Pooled Week 1 customer-hours")

p=read("rolling_5yr_annual_picks_abs")
p=p[p.rule.isin([w1,all4])].pivot(index="eval_year",columns="rule",values="selected_fips_sorted")
names=ref.set_index("fips").county.to_dict()
rows=[]
for yr,r in p.iterrows():
    f,g=set(r[w1].split("|")),set(r[all4].split("|"))
    assert len(f)==len(g)==3 and len(f-g)<=1
    rows.append([yr," + ".join(names[v] for v in sorted(f&g)),
                 next((names[v] for v in f-g),"—"),next((names[v] for v in g-f),"—")])
choices=pd.DataFrame(rows,columns=["year","shared","week1_only","all4_only"])
assert list(choices.loc[choices.week1_only!="—","year"])==["FY2021","FY2025"]
fig,ax=new()
for x,txt in zip([.22,1.84,7.43,9.65],["Year","Shared counties","Week 1 only","All four only"]):
    label(ax,x,4.58,txt,15,muted,bold=True)
for i,(yr,shared,f,g) in enumerate(rows):
    y=3.83-i*.68
    rule(ax,y+.35)
    for x,txt in zip([.22,1.84,7.43,9.65],[yr,shared,f,g]):
        label(ax,x,y,txt,15 if x==1.84 else 16,teal if x==7.43 and f!="—" else navy,bold=x==.22)
rule(ax,.71)
label(ax,.24,.32,"The lists were identical in FY2022, FY2023 and FY2024. Dashes indicate no difference.",14,muted)
save(fig,"03_county_swaps",choices,["rolling_5yr_annual_picks_abs","data/reference/county_food_insecurity.csv"],
     "Only two years differed. Week 1 selected Carroll instead of Grafton in FY2021 and Belknap instead of Windham in FY2025.")

s=read("list_stability_summary")
s=s[s.train_availability_pool==15].set_index("rule").loc[[w1,all4,rob]]
assert list(s.changed_lists)==[9,9,18]
tbl=pd.DataFrame({"label":labels,"value":s.pct_changed.to_numpy(),"changes":s.changed_lists.to_numpy(),"trials":s.eligible_year_deletions.to_numpy()})
fig,ax=new()
for row,y in zip(tbl.itertuples(),[4.12,2.86,1.6]):
    label(ax,.24,y,row.label,18)
    c=rust if row.changes==18 else teal
    ax.barh(y,row.value*.385,left=3.65,color=c,height=.41)
    label(ax,3.83+row.value*.385,y,f"{row.changes}/{row.trials}   ({row.value:.2f}%)",16,c,bold=True)
rule(ax,.8)
label(ax,.24,.38,"Share of annual lists that changed after refitting. The 143 tests reuse 48 historical months.",14,muted)
save(fig,"04_list_turnover",tbl,["list_stability_summary"],
     "Removing a training month changed nine of 143 lists for each simple rule and 18 for the robust rule.")


q=read("eligibility_all_rules_59m").set_index("rule").loc[[w1,all4,rob]].reset_index()
assert q.n_scored.eq(59).all() and q.denominator_ch.eq(5434446.75).all()
fig,ax=new()
for x,txt in [(3.52,"15 required"),(8.17,"29 required"),(10.15,"Change")]:
    label(ax,x,4.56,txt,15,muted,"center",True)
for i,(row,y) in enumerate(zip(q.itertuples(),[3.70,2.60,1.50])):
    c=teal if i==2 else navy
    label(ax,.23,y,labels[i],16,c,bold=i==2)
    label(ax,3.52,y,f"{row.original_15_pct:.2f}%",18,c,"center",True)
    label(ax,8.17,y,f"{row.strict_29_pct:.2f}%",18,c,"center",True)
    ax.annotate("",xy=(7.21,y),xytext=(4.45,y),arrowprops=dict(arrowstyle="->",color=c,lw=2))
    label(ax,10.15,y,f"{row.strict_minus_original_pp:+.2f} pp",17,c,"center",True)
rule(ax,.78)
label(ax,.23,.36,"Only the training requirement changes. Both score the same 15 candidates over 59 months.",14,muted)
save(fig,"05_history_rule",q,["eligibility_all_rules_59m"],
     "Requiring all 29 counties to have observations in training raises robust coverage from 33.85% to 51.89%.")

evt=read("eligibility_event_sensitivity")
r=evt[evt.rule==rob].set_index("omitted_cycles").loc[["none","2024-04","2020-12","2024-04|2020-12"]]
tbl=pd.DataFrame({"label":["All 59 months","Without Apr 2024","Without Dec 2020","Without both"],
                  "value":r.strict_minus_original_pp.to_numpy(),"net_diff_ch":r.net_diff_ch.to_numpy()})
bars("06_two_months",tbl,["eligibility_event_sensitivity"],
     "The robust rule gained 18.04 percentage points with stricter training. Omitting both months changes the gap to minus 0.58.",
     "Robust rule only  /  Stricter minus original coverage in percentage points  /  Lists held fixed",True)

p=read("eligibility_crossover_picks")
p=p[(p.train_availability_pool==29)&(p.test_availability_pool==15)&p.rule.isin([rob,w1])]
p=p.set_index(["eval_year","rule"]).sort_index()
raw=pd.read_csv(root/"data/processed/county_weeks_2019_2025.csv",dtype={"fips":str})
m=raw[(raw.week==1)&raw.fips.isin(ids)].pivot(index="cycle",columns="fips",values="week_ch").reindex(columns=ids)
records=[]
for fy in range(2021,2026):
    yr=f"FY{fy}"
    te=m.loc[f"{fy-1}-10":f"{fy}-09"].dropna()
    by={}
    for name in [rob,w1]:
        rec=p.loc[(yr,name),:]
        sel=rec.selected_fips_sorted.split("|")
        assert len(set(sel))==3
        by[name]=te[sel].sum(axis=1)
        assert by[name].sum()==rec.selected_ch and te.to_numpy().sum()==rec.denominator_ch
    for cyc in te.index:
        records.append([cyc,yr,by[rob][cyc],by[w1][cyc],te.loc[cyc].sum()])
detail=pd.DataFrame(records,columns=["cycle","fy","robust_ch","week1_ch","denominator_ch"])
detail["net_ch"]=detail.robust_ch-detail.week1_ch
base=detail.net_ch.sum()
den=detail.denominator_ch.sum()
detail["gap_without_cycle_pp"]=100*(base-detail.net_ch)/(den-detail.denominator_ch)
changed=p.selected_fips_sorted.unstack()
assert changed[changed[rob]!=changed[w1]].index.tolist()==["FY2021"]
assert len(detail)==59 and den==5434446.75 and base==85945.75
assert detail.loc[detail.gap_without_cycle_pp<0,"cycle"].tolist()==["2020-12"]
drop=float(detail.loc[detail.cycle=="2020-12","gap_without_cycle_pp"].iloc[0])
assert round(drop,2)==-0.95
detail.to_csv(out/"strict_head_to_head.csv",index=False)
fig,ax=new()
for y,txt,x in [(3.68,"All 59 months",100*base/den),(2.08,"Without Dec 2020",drop)]:
    c=rust if x<0 else teal
    label(ax,.23,y,txt,18)
    ax.barh(y,x*1.75,left=6.72,color=c,height=.47)
    label(ax,6.72+x*1.75+(.13 if x>=0 else -.13),y,f"{x:+.2f} pp",17,c,"left" if x>=0 else "right",True)
ax.plot([6.72,6.72],[1.28,4.47],lw=1.6,color=muted)
label(ax,6.72,4.69,"Equal coverage",14,muted,"center")
rule(ax,.88)
label(ax,.22,.43,"Robust minus Week 1 coverage  /  Both require 29 counties in training  /  Lists held fixed",14,muted)
save(fig,"07_strict_head_to_head",pd.DataFrame({"sample":["all","omit_2020_12"],"gap_pp":[100*base/den,drop]}),
     ["eligibility_crossover_picks","data/processed/county_weeks_2019_2025.csv","data/reference/county_food_insecurity.csv"],
     "The 1.58 point lead over Week 1 comes from FY2021 alone. Excluding December 2020 gives Week 1 a 0.95 point lead.")

t=read("ml_tree_ablation").set_index("target_scale")
h=read("expanding_ml_online_summary").set_index("method")
assert t.n_scored.eq(59).all()
tbl=pd.DataFrame({"label":["Prior mean","Hedge leader","Tree, log target","Tree, raw target"],
    "value":[t.at["log1p","prior_mean_only_pct"],h.at["Online: Hedge Top-Expert","pooled_coverage_pct"],
             t.at["log1p","tree_plus_prior_mean_pct"],t.at["raw","tree_plus_prior_mean_pct"]]})
bars("08_monthly_methods",tbl,["ml_tree_ablation","expanding_ml_online_summary"],
     "Monthly prior mean reached 45.64%, Hedge 44.97% and the two trees 43.47% and 43.35%.",
     "Monthly decisions  /  59 scored months  /  Trees break ties by prior mean  /  scikit-learn 1.8.0")

t=read("state_matched_screens")
t=t[t.benchmark_pool=="all_same_state_counts"].set_index("rule").loc[[w1,all4]].reset_index()
assert t.n_groups.eq(2059200).all()
fig,ax=new()
for i,(row,y) in enumerate(zip(t.itertuples(),[3.48,1.96])):
    label(ax,.23,y,labels[i],17,bold=True)
    x=3.47
    for count,color in [(row.n_lower,line),(row.n_same,navy),(row.n_higher,teal)]:
        width=6.18*count/row.n_groups
        ax.barh(y,width,height=.48,left=x,color=color)
        x+=width
    label(ax,11.63,y,f"{row.pct_groups_higher:.2f}%",18,teal,"right",True)
label(ax,3.47,4.48,"Lower or tied",15,muted)
label(ax,9.65,4.48,"Higher coverage than the study group",15,teal,"right",True)
rule(ax,.89)
label(ax,.22,.43,"2,059,200 state-matched groups  /  52 shared months  /  All 29 counties in the denominator",14,muted)
save(fig,"09_screen_benchmark",t,["state_matched_screens"],
     "46.33% of state-matched groups covered more regional hours using Week 1 and 60.17% using all four weeks.")

d=read("list_stability_details")
keys=["eval_year","rule","omitted_cycle"]
a=d[d.train_availability_pool==15]
b=d[d.train_availability_pool==29]
j=a.merge(b,on=keys,suffixes=("_15","_29"),validate="one_to_one")
assert len(j)==len(b)==279
outcome=j.groupby("rule").agg(n=("eval_year","size"),changes_15=("changed_15","sum"),changes_29=("changed_29","sum")).loc[[w1,all4,rob]]
assert outcome.values.tolist()==[[93,6,5],[93,6,15],[93,14,8]]
outcome.to_csv(out/"matched_turnover.csv")
(out/"manifest.json").write_text(json.dumps({
    "study_source_digest":prov["source_sha256"],"study_commit":prov["git_commit"],
    "charts":manifest,"supplementary":{"strict_head_to_head.csv":"Sources as for chart 07",
    "matched_turnover.csv":sha(result/"list_stability_details.csv")}},indent=2)+"\n")
print("Generated",len(manifest),"PNG/SVG/CSV sets, two supplemental tables and manifest in",out)
