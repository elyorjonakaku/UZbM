import sys, os, math; sys.path.insert(0, os.path.dirname(__file__))
from data_from_notebook import *
import pandas as pd
from scipy.stats import binomtest
O="outputs"
rows=[]
for n,t,f,c,cw in INTRINSIC:
    rows.append(dict(tokenizer=n,tokens=t,fertility=f,compression=c,continued=cw,
        implied_words=round(t/f),implied_bytes=round(t*c)))
d=pd.DataFrame(rows)
uni=d.set_index('tokenizer').loc["Uzbek-Unigram (32k)","tokens"]; mv=d.set_index('tokenizer').loc["Morpho v2 (32k, proposed)","tokens"]
d["ratio_vs_unigram"]=(d.tokens/uni).round(3); d["ratio_vs_morpho"]=(d.tokens/mv).round(3)
d.to_csv(f"{O}/table_intrinsic.csv",index=False); print(d.to_string())
print("implied words spread %.2f%%, bytes spread %.2f%%"%(100*(d.implied_words.max()/d.implied_words.min()-1),100*(d.implied_bytes.max()/d.implied_bytes.min()-1)))
print("Morpho v2 vs GPT-4o token reduction %.1f%%"%(100*(1-mv/851161)))
print("Unigram vs GPT-4o reduction %.1f%%"%(100*(1-uni/851161)))
print("Morpho v2 extra tokens vs Unigram %.1f%%, vs BPE %.1f%%"%(100*(mv/uni-1),100*(mv/573726-1)))
# gold set stats
G=[s.split('+') for s in GOLD_SEG]
print("gold words",len(G),"boundaries",sum(len(g)-1 for g in G),"mean morphemes %.2f"%(sum(map(len,G))/len(G)),"mean len %.1f"%(sum(len(''.join(g)) for g in G)/len(G)))
# exact sign tests and Holm
sig=[]
for k,(w,l,t) in WINLOSS.items():
    p=binomtest(w,w+l,0.5).pvalue; sig.append(dict(comparison=k,wins=w,losses=l,ties=t,p_sign_exact=p))
    print(k,"sign p=%.4f"%p)
pd.DataFrame(sig).to_csv(f"{O}/table_sign_tests.csv",index=False)
P=pd.DataFrame(PAIRED,columns=["comparison","metric","diff","lo","hi","p"])
P["p_bound"]=P.p.where(P.p>0,2/10000)  # resolution limit of 10,000 resamples (two-sided)
order=P.p_bound.sort_values().index; m=len(P); adj={}; run=0
for i,ix in enumerate(order):
    run=max(run,min(1,(m-i)*P.loc[ix,"p_bound"])); adj[ix]=run
P["p_holm"]=pd.Series(adj); P.to_csv(f"{O}/table_paired_bootstrap.csv",index=False); print(P.to_string())
print("CI half-widths strict:",[ (r[0],(r[1][2]-r[1][1])/2) for r in MORPH])
