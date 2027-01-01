"""Recreate summary figures from the archived notebook outputs; no model or data access."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results/recorded"
FIGURES = ROOT / "assets/figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "figure.dpi": 140})
BLUE, TEAL, GOLD, GRAY = "#245CB5", "#00897B", "#C58A18", "#8794A4"
def read(pattern, index_col=None):
    matches = list(RECORDS.glob(pattern))
    if len(matches) != 1:
        raise ValueError((pattern, matches))
    return pd.read_csv(matches[0], index_col=index_col)
def save(fig, name):
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# The evaluation settings differ; show separate panels rather than a single ranking.
agents = read("08*16_01*csv", 0)
final = read("10*14_11*csv")
baseline = read("10*03_03*csv", 0)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True)
panels = [
    ("Raw questions · validation (240)", ["Base model", "SFT (generation)", "GRPO step 100 (restricted)", "GRPO (4 updates)", "SAPO (4 updates)"], [.116667,.395833,.404167,.4,.4]),
    ("Agent · balanced validation (64)", ["Single-turn SFT", "Agent SFT (128)", "Agent GRPO", "Agent SFT (512)"], [agents.loc[x,"diagnostic_accuracy"] for x in ["single_turn_sft","original_sft_128","original_agent_grpo","sft_512"]]),
    ("Structured input · validation (240)", ["Initial SFT", "Hard labels (best)", "KD (best)", "Logistic teacher"], [.2,final.query("experiment == 'hard'").diagnostic_accuracy.max(),final.query("experiment == 'kd'").diagnostic_accuracy.max(),.975])]
for ax,(title,labels,values) in zip(axes,panels):
    ax.barh(labels, values, color=[GRAY]+[BLUE]*(len(labels)-1), height=.60)
    ax.invert_yaxis(); ax.set_title(title, fontsize=11, loc="left"); ax.set_xlim(0,1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="x",alpha=.16); ax.set_axisbelow(True)
    for i,v in enumerate(values): ax.text(v+.02,i,f"{v:.1%}",va="center",fontsize=9)
fig.suptitle("Validation performance across experimental stages",fontsize=16,fontweight="bold",x=.02,ha="left")
fig.text(.02,.02,"Different inputs, sample sets and evaluation methods: panels are descriptive, not a matched ranking. Step 100 uses restricted class probabilities.",fontsize=9,color="#4B5563")
fig.tight_layout(rect=[0,.07,1,.90]); save(fig,"validation_overview.png")

curves=read("10*10_15*complete_learning*csv")
fig,axs=plt.subplots(1,3,figsize=(13,4.1))
for experiment,color,label in [("hard",BLUE,"Hard labels"),("kd",TEAL,"Hard + KD")]:
    c=curves[curves.experiment==experiment]; f=final[final.experiment==experiment]
    axs[0].plot(c.global_processed_samples,c.diagnostic_accuracy,"o-",color=color,label=label,ms=4)
    axs[1].plot(c.global_processed_samples,c.hard_loss,"o-",color=color,label=label,ms=4)
    axs[2].plot(f.processed_samples,f.diagnostic_accuracy,"o-",color=color,label=label,ms=4)
for ax,title,xlabel,ylabel in zip(axs,["Three-epoch accuracy","Three-epoch hard loss","Lower-LR refinement"],["Cumulative sample exposures","Cumulative sample exposures","Additional sample exposures"],["Accuracy","Cross-entropy","Accuracy"]):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.18)
for ax in (axs[0],axs[2]): ax.yaxis.set_major_formatter(PercentFormatter(1))
axs[0].axhline(.975,color=GRAY,ls="--",lw=1,label="Teacher (97.5%)"); axs[0].legend(frameon=False,fontsize=8)
axs[2].set_ylim(.87,.935); axs[2].legend(frameon=False,fontsize=8)
fig.suptitle("Distillation learning curves · validation n=240",fontsize=15,fontweight="bold")
fig.tight_layout(); save(fig,"structured_learning_curves.png")

cal=read("11*25_04*csv",0); per=read("11*25_06*csv")
fig,axs=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1,1.6]})
models=["teacher","hard","kd"]; names=["Logistic teacher","Hard labels","Hard + KD"]; colors=[GOLD,BLUE,TEAL]
acc=cal.loc["accuracy",models].astype(float).values
lo=cal.loc["accuracy_ci95_lower",models].astype(float).values; hi=cal.loc["accuracy_ci95_upper",models].astype(float).values
axs[0].bar(names,acc,color=colors,width=.64)
axs[0].errorbar(range(3),acc,yerr=[acc-lo,hi-acc],fmt="none",color="#263238",capsize=4)
for i,(v,n) in enumerate(zip(acc,[823,767,760])): axs[0].text(i,v-.085,f"{v:.2%}\n{n}/864",ha="center",color="white",fontweight="bold",fontsize=11)
axs[0].set_ylim(0,1.05); axs[0].set_title("Overall accuracy + 95% CI"); axs[0].tick_params(axis="x",labelrotation=12)
x=np.arange(len(per)); w=.25
for i,(m,l,c) in enumerate(zip(models,names,colors)): axs[1].bar(x+(i-1)*w,per[m+"_accuracy"],width=w,color=c,label=l)
axs[1].set_xticks(x,per["class"]); axs[1].set_ylim(0,1.12); axs[1].set_title("Per-class accuracy"); axs[1].legend(frameon=False,ncol=3,fontsize=8,loc="upper center")
for ax in axs: ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="y",alpha=.15); ax.set_axisbelow(True)
fig.suptitle("Official balanced test · 864 examples",fontsize=15,fontweight="bold")
fig.text(.02,.02,"Student class selection uses restricted digit logits. Hard vs KD: paired exact McNemar p = 0.3105.",fontsize=9,color="#4B5563")
fig.tight_layout(rect=[0,.06,1,.93]); save(fig,"official_test_summary.png")

sf=read("05*57_07*csv",0); gr=read("05*58_09*csv",0)
fig,axs=plt.subplots(1,2,figsize=(9.5,4.5),layout="constrained")
for ax,df,t in zip(axs,[sf,gr],["SFT reference","GRPO · step 100"]):
    a=df.iloc[:6,:6].astype(float).values
    im=ax.imshow(a,vmin=0,vmax=.3,cmap="Blues")
    ax.set_xticks(range(6),list("123456")); ax.set_yticks(range(6),list("123456"))
    ax.set(xlabel="Predicted class (C1–C6)",ylabel="True class (C1–C6)",title=t)
    for i in range(6):
        for j in range(6): ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if a[i,j]>.19 else "#172B4D")
fig.colorbar(im,ax=axs,shrink=.8,label="Mean probability")
fig.suptitle("GRPO shifts global class priors without clear discrimination",fontweight="bold")
save(fig,"grpo_class_probabilities.png")

ab=read("07*49_07*csv",0)
fig,ax=plt.subplots(figsize=(7.5,4.0))
x=np.arange(2); w=.32
for i,(col,l,c) in enumerate([("agent_sft","Agent SFT",BLUE),("agent_grpo","Agent GRPO",TEAL)]):
    vals=ab.loc[["normal_accuracy","masked_accuracy"],col].astype(float).values
    bars=ax.bar(x+(i-.5)*w,vals,width=w,color=c,label=l)
    ax.bar_label(bars,labels=[f"{v:.2%}" for v in vals],padding=4)
ax.set_xticks(x,["Real observations","All values masked"]); ax.set_ylim(0,.60); ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylabel("Diagnostic accuracy"); ax.set_title("Tool observation ablation · balanced validation (64)",loc="left"); ax.legend(frameon=False,loc="upper right"); ax.grid(axis="y",alpha=.16); ax.set_axisbelow(True)
fig.tight_layout(); save(fig,"agent_observation_ablation.png")
