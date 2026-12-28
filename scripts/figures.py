import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from data_from_notebook import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#7a7a7a","axes.labelcolor":"#222","xtick.color":"#444","ytick.color":"#444","savefig.dpi":300})
GRAY,BLUE,ORANGE,AQUA="#9c9c9c","#257de0","#f47230","#00b894"
O="outputs"
def save(fig,name):
    fig.savefig(f"{O}/{name}.png",dpi=300,bbox_inches="tight",facecolor="white"); fig.savefig(f"{O}/{name}.pdf",bbox_inches="tight"); plt.close(fig)

# Figure 1 - pipeline
fig,ax=plt.subplots(figsize=(7.2,3.1)); ax.axis("off"); ax.set_xlim(0,100); ax.set_ylim(0,44)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=c,ec="#555",lw=0.8))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=6.5)
def arr(x1,y1,x2,y2): ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color="#444",lw=0.9))
box(1,30,17,11,"(a) uz Wikipedia\n246,729 articles\n(20231101.uz)","#eef3fb")
box(23,30,19,11,"Cleaning, apostrophe\nnormalisation, dedup.\n1,285,887 paragraphs","#eef3fb")
box(47,30,19,11,"Random 80/20 split\ntrain 1,028,709\ntest 257,178 lines","#eef3fb")
box(71,30,27,11,"Evaluation sample:\nfirst 10,000 test lines\n(≈334 k words, 2.57 MB)","#eef3fb")
for a,b in [(18.4,23),(42.4,47),(66.4,71)]: arr(a+0.4,35.5,b-0.4,35.5)
box(1,13,22,12,"(b) Baselines (Task 1)\nBPE-32k, Unigram-32k\n+ 4 multilingual LLM\ntokenizers","#f3f3f3")
box(27,13,22,12,"(c) Morpho v2 (Task 2)\nword counts → gated\nsuffix stripping →\nUnigram-32k training","#fde8dc")
box(53,13,22,12,"(d) Morpho-Viterbi (Task 3)\nmin-token decoding with\nmorphological\ntie-breaking, w∈{0,…,1}","#fde8dc")
box(79,13,19,12,"(e) Evaluation (Task 4)\nF, C, CW, round-trip;\nStrict / Boundary / F1\n+ bootstrap","#e3f6f0")
for x in (12,38,64): arr(x,29.6,x,25.6)
arr(23.4,19,26.6,19); arr(49.4,19,52.6,19); arr(75.4,19,78.6,19)
ax.text(50,4.5,"20-word gold morpheme set (77 internal boundaries) → word-level paired bootstrap (10,000 resamples), Holm correction",ha="center",fontsize=7.2,color="#333")
arr(88.5,12.6,88.5,7.2)
save(fig,"figure_1_pipeline")

# Figure 2 - intrinsic
names=[r[0] for r in INTRINSIC]; col=[GRAY]*4+[BLUE,BLUE,ORANGE]
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,idx,lab,ttl in [(axs[0],2,"Fertility [tokens/word] (lower is better)","(a)"),(axs[1],3,"Compression [bytes/token] (higher is better)","(b)")]:
    v=[r[idx] for r in INTRINSIC]; y=range(len(v))
    ax.barh(y,v,color=col,height=0.62,edgecolor="white",linewidth=1.5)
    for yi,vi in zip(y,v): ax.text(vi+0.05,yi,f"{vi:.3f}",va="center",fontsize=7.5)
    ax.set_xlabel(lab,fontsize=8); ax.set_title(ttl,loc="left",fontsize=9,fontweight="bold")
    ax.grid(axis="x",color="#e5e5e5",lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0,max(v)*1.2)
axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names,fontsize=7.8); axs[0].invert_yaxis()
fig.tight_layout(); save(fig,"figure_2_intrinsic")

# Figure 3 - morphological metrics with CI
sel=[MORPH[0],MORPH[1],MORPH[2],MORPH[4]]; cols=[BLUE,AQUA,ORANGE,GRAY]
labs=["Uzbek-Unigram (32k)*","Uzbek-BPE (32k)","Morpho v2 (32k)","Character-level"]
fig,axs=plt.subplots(1,3,figsize=(7.2,2.5),sharey=True)
for ax,k,t in [(axs[0],1,"(a) Strict root MBP [%]"),(axs[1],2,"(b) Boundary MBP [%]"),(axs[2],5,"(c) Boundary F1 [%]")]:
    for i,(r,c) in enumerate(zip(sel,cols)):
        v,lo,hi=r[k]; ax.plot([lo,hi],[i,i],color=c,lw=2,solid_capstyle="round")
        ax.plot(v,i,"o",ms=7,color=c,mec="white",mew=1.5); ax.text(v,i-0.3,f"{v:.1f}",ha="center",fontsize=7)
    ax.set_xlim(-5,105); ax.set_title(t,loc="left",fontsize=8.5,fontweight="bold"); ax.grid(axis="x",color="#e5e5e5",lw=0.6)
axs[0].set_yticks(range(4)); axs[0].set_yticklabels(labs,fontsize=7.8); axs[0].set_ylim(3.6,-0.7)
fig.tight_layout(); save(fig,"figure_3_morph_ci")

# Figure 4 - trade-off and paired differences
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1,1.15]))
ax=axs[0]
pts=[("Uzbek-Unigram",1.412,MORPH[0][5],BLUE),("Uzbek-BPE",1.716,MORPH[1][5],AQUA),("Morpho v2",1.666,MORPH[2][5],ORANGE),("Morpho-Viterbi (w=0–1)",1.411,MORPH[3][5],"#6aabf1")]
for n,f,(v,lo,hi),c in pts:
    ax.plot([f,f],[lo,hi],color=c,lw=2,alpha=0.8); ax.plot(f,v,"o",ms=7,color=c,mec="white",mew=1.5)
ax.annotate("Uzbek-Unigram /\nMorpho-Viterbi",(1.412,55.9),(1.44,38),fontsize=7,arrowprops=dict(arrowstyle="-",color="#888",lw=0.6))
ax.text(1.676,73.1,"Morpho v2",fontsize=7,va="center"); ax.text(1.726,59.2,"Uzbek-BPE",fontsize=7,va="center")
ax.set_xlabel("Fertility [tokens/word]  (← more efficient)",fontsize=8); ax.set_ylabel("Boundary F1 [%] ± 95% CI",fontsize=8)
ax.set_xlim(1.36,1.82); ax.set_ylim(30,90); ax.grid(color="#eeeeee",lw=0.6); ax.set_title("(a)",loc="left",fontweight="bold",fontsize=9)
ax=axs[1]
lab=[f"{c.replace('Morpho v2 vs ','vs ')}: {m}" for c,m,*_ in PAIRED]
for i,(c,m,d,lo,hi,p) in enumerate(PAIRED):
    ax.plot([lo,hi],[i,i],color=ORANGE,lw=2); ax.plot(d,i,"D",ms=6,color=ORANGE,mec="white",mew=1.2); ax.text(hi+1.5,i,f"+{d:.1f}",va="center",fontsize=7.5)
ax.axvline(0,color="#555",lw=0.8,ls="--"); ax.set_yticks(range(4)); ax.set_yticklabels(lab,fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("Paired difference, Morpho v2 − baseline [p.p.]",fontsize=8); ax.set_xlim(-5,72); ax.grid(axis="x",color="#eeeeee",lw=0.6)
ax.set_title("(b)",loc="left",fontweight="bold",fontsize=9)
fig.tight_layout(); save(fig,"figure_4_tradeoff")
print("ok")
