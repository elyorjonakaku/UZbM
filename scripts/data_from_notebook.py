"""Values transcribed verbatim from the outputs stored in Scopus_uchun.ipynb (cells 4, 7, 10, 13, 14, 15)."""
INTRINSIC = [  # name, total tokens, fertility, compression B/T, continued words %
 ("GPT-4 (cl100k_base)",1007193,3.013,2.550,82.61),
 ("GPT-4o (o200k_base)",851161,2.546,3.018,81.41),
 ("LLaMA-3 (128k BPE)",988582,2.957,2.598,82.39),
 ("Qwen-2.5 (152k BPE)",1037597,3.104,2.476,85.01),
 ("Uzbek-BPE (32k)",573726,1.716,4.477,65.82),
 ("Uzbek-Unigram (32k)",471894,1.412,5.443,25.94),
 ("Morpho v2 (32k, proposed)",556810,1.666,4.613,60.52),
]
EXTRA = {"Uzbek-Unigram (32k)":dict(rt=100.0,used=65.9,lps=338.0),
         "Uzbek-BPE (32k)":dict(rt=100.0,used=67.0,lps=675.7)}
VITERBI = [(0.0,1.410,5.450,25.94),(0.3,1.410,5.450,25.94),(0.6,1.411,5.447,25.94),(1.0,1.412,5.442,25.94)]
MORPH = [ # name, (val,lo,hi) for Strict, Boundary, P, R, F1
 ("Uzbek-Unigram (32k)",(25.0,10.0,45.0),(25.0,10.0,45.0),(80.5,70.3,90.2),(42.9,33.8,51.8),(55.9,46.0,65.0)),
 ("Uzbek-BPE (32k)",(35.0,15.0,55.0),(70.0,50.0,90.0),(64.6,49.3,79.2),(54.5,44.9,62.8),(59.2,47.3,69.4)),
 ("Morpho v2 (32k)",(65.0,45.0,85.0),(75.0,55.0,95.0),(86.0,78.3,93.9),(63.6,52.1,74.7),(73.1,64.0,81.4)),
 ("Morpho-Viterbi (w=0.0-1.0)",(25.0,10.0,45.0),(25.0,10.0,45.0),(80.5,70.3,90.2),(42.9,33.8,51.8),(55.9,46.0,65.0)),
 ("Character-level (reference)",(0.0,0.0,0.0),(100.0,100.0,100.0),(21.2,19.4,23.3),(100.0,100.0,100.0),(34.9,32.5,37.8)),
]
PAIRED = [ # comparison, metric, diff pp, lo, hi, bootstrap p (0.0 means no resample <= 0 out of 10,000)
 ("Morpho v2 vs Uzbek-Unigram","Boundary F1",17.2,4.7,31.1,0.0042),
 ("Morpho v2 vs Uzbek-Unigram","Strict Root MBP",40.0,20.0,60.0,0.0),
 ("Morpho v2 vs Uzbek-BPE","Boundary F1",14.0,3.2,25.6,0.0098),
 ("Morpho v2 vs Uzbek-BPE","Strict Root MBP",30.0,10.0,50.0,0.0020),
]
WINLOSS = {"Morpho v2 vs Uzbek-Unigram":(8,0,12),"Morpho v2 vs Uzbek-BPE":(6,0,14)}
GOLD_SEG = ["maktab+lar+imiz+da+gi+lar+dan+mi+siz","kitob+xon+lar+imiz+ning","universitet+imiz+da+gi",
 "o'qituvchi+lar+imiz+ga","texnologiya+lar+i+ning","tadqiqot+chi+lar+imiz+dan","rivojlan+ayotgan+lig+i+ni",
 "boshqar+uvchi+lar+imiz","axborot+lash+tir+ish+ning","kompyuter+lash+tir+il+gan","talaba+lar+imiz+ning",
 "ishla+yotgan+lar+dan+miz","qurilish+lar+imiz+da","bog'+lar+imiz+da+gi+lar+ga","davlat+lar+aro",
 "bilim+don+lar+imiz+dan","shahar+lar+imiz+ning","do'st+lar+imiz+niki+da","til+shunos+lar+imiz+ning","dastur+chi+lar+imiz+ga"]
CORPUS = dict(articles=246729, paragraphs=1285887, train_lines=1028709, test_lines=257178,
              train_mb=252.36, test_mb=62.73, train_words=32795498, test_words=8150310, eval_lines=10000)
