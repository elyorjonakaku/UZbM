#!/usr/bin/env python3
"""
revision_experiments.py - reproducible pipeline for the article
"Frequency-Gated Morphological Pre-Segmentation for Uzbek Subword Tokenization".

It reproduces the original notebook (Scopus_uchun.ipynb) and adds the analyses
requested for revision:
  * article-level train/test split (--split article) to remove paragraph leakage;
  * external gold morpheme file (--gold gold.tsv, one "kitob+lar+i" per line);
  * bootstrap 95% CIs over test lines for fertility / compression;
  * vocabulary-size sweep (--vocab 16000 32000 48000) and keep_top_words ablation;
  * paired word-level bootstrap, exact sign test and Holm correction;
  * 300 DPI figures and CSV tables in outputs/, environment log.

Google Colab (3 steps):
  1) !pip install -q datasets tokenizers tiktoken transformers pandas matplotlib scipy
  2) upload this file (from google.colab import files; files.upload())
  3) !python revision_experiments.py --split paragraph          # reproduces the paper
     !python revision_experiments.py --split article --vocab 16000 32000 48000 --keep 5000 20000 50000
Local smoke test without internet:  python revision_experiments.py --demo
DEMO mode uses a synthetic corpus; its numbers must NOT be reported as results.
"""
import argparse, json, math, os, platform, random, re, subprocess, sys, time
from collections import Counter

import numpy as np
import pandas as pd

OUT = "outputs"
SEED = 42

# --------------------------------------------------------------------------- MODULE 0/1: environment + determinism
def setup(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    os.makedirs(OUT, exist_ok=True)
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    except Exception:
        freeze = ""
    with open(f"{OUT}/environment.txt", "w", encoding="utf-8") as f:
        f.write(f"python {sys.version}\nplatform {platform.platform()}\nprocessor {platform.processor()}\n"
                f"cpu_count {os.cpu_count()}\n\n{freeze}")

# --------------------------------------------------------------------------- MODULE 2: data
APOS = re.compile(r"[‘’`ʻʼ]")
def clean_uzbek_text(text):
    text = APOS.sub("'", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?;:\-\(\)\"']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_corpus(split="paragraph", demo=False, min_len=30):
    """Returns train, test lists of paragraphs."""
    if demo:
        print("[DEMO / SINTETIK REJIM] synthetic corpus - numbers are NOT research results")
        stems = ["kitob", "maktab", "talaba", "shahar", "dastur", "bilim", "davlat", "til", "o'qituvchi", "tizim"]
        sfx = ["", "lar", "larimiz", "ning", "da", "dagi", "lardan", "imizga", "i", "ni"]
        rng = random.Random(SEED)
        arts = [[" ".join(rng.choice(stems) + rng.choice(sfx) for _ in range(rng.randint(8, 20))) + "."
                 for _ in range(rng.randint(2, 6))] for _ in range(1500)]
        arts.append([" ".join(seg.replace("+", "") for seg in DEFAULT_GOLD) + " qwxyzjvfhp."] * 3)
    else:
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", "20231101.uz", split="train")
        arts = [[clean_uzbek_text(p) for p in item["text"].split("\n")] for item in ds]
    arts = [[p for p in a if len(p) >= min_len] for a in arts]
    rng = random.Random(SEED)
    if split == "article":                       # no article contributes to both sides
        rng.shuffle(arts); k = int(0.8 * len(arts))
        seen, tr, te = set(), [], []
        for a in arts[:k]:
            for p in a:
                if p not in seen: seen.add(p); tr.append(p)
        for a in arts[k:]:
            for p in a:
                if p not in seen: seen.add(p); te.append(p)   # global dedup, train has priority
    else:                                         # notebook behaviour (paragraph-level)
        paras = list(set(p for a in arts for p in a))
        paras.sort(); rng.shuffle(paras)  # sort first: set order is not stable across runs
        k = int(0.8 * len(paras)); tr, te = paras[:k], paras[k:]
    for name, lines in (("uzbek_train.txt", tr), ("uzbek_test.txt", te)):
        with open(name, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"split={split}: train {len(tr):,} | test {len(te):,} paragraphs")
    return tr, te

# --------------------------------------------------------------------------- MODULE 3: tokenizers
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
PRETOK_RE = r"\s?[A-Za-z]+(?:'[A-Za-z]+)*|\s?[0-9]+|\s?[^\sA-Za-z0-9]+|\s+"
SEP = "\u2063"
LAYERS = [re.compile(p + r"$") for p in [
    r"(?:mikin|mikan|misiz|misan|chi|mi|ku|yu)",
    r"(?:dagi|niki|ning|dan|ga|ka|qa|da|ta|ni)",
    r"(?:imiz|ingiz|lari|im|ing|si|i|m|ng)",
    r"(?:lar)", r"(?:dagi|dan|da)", r"(?:lar)", r"(?:moqda|yapti|gan|di)"]]

def train_bpe(path, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
    tok.train([path], trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"]))
    return tok

def train_unigram(path, vocab):
    tok = Tokenizer(models.Unigram())
    tok.pre_tokenizer = pre_tokenizers.Metaspace(); tok.decoder = decoders.Metaspace()
    tok.train([path], trainers.UnigramTrainer(vocab_size=vocab, unk_token="<unk>",
                                              special_tokens=["<unk>", "<|endoftext|>"]))
    return tok

class UzbekMorphoV2:
    """Frequency-gated morphological pre-segmentation + Unigram (as in the notebook)."""
    def __init__(self, vocab_size=32000, keep_top_words=20000, min_stem_len=3, min_stem_freq=20):
        self.vocab_size, self.keep_top_words = vocab_size, keep_top_words
        self.min_stem_len, self.min_stem_freq = min_stem_len, min_stem_freq
        self.freq, self.keep, self._cache = Counter(), set(), {}

    def count(self, path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                self.freq.update(w.lower() for w in WORD_RE.findall(line))
        self.keep = {w for w, _ in self.freq.most_common(self.keep_top_words)}

    def _segment_lower(self, w):
        if w in self.keep or len(w) <= 4:
            return [w]
        stem, sfx = w, []
        for pat in LAYERS:
            m = pat.search(stem)
            if not m:
                continue
            cand = stem[:m.start()]
            if len(cand) >= self.min_stem_len and (cand in self.keep or self.freq.get(cand, 0) >= self.min_stem_freq):
                sfx.insert(0, m.group(0)); stem = cand
                if stem in self.keep:
                    break
        if len(sfx) > 1:
            sfx = ["".join(sfx)]
        return [stem] + sfx

    def segment_word(self, word):
        low = word.lower()
        parts = self._cache.get(low) or self._cache.setdefault(low, self._segment_lower(low))
        out, i = [], 0
        for p in parts:
            out.append(word[i:i + len(p)]); i += len(p)
        return out

    def pre(self, text):
        return WORD_RE.sub(lambda m: SEP.join(self.segment_word(m.group(0))), text)

    def train(self, path, seg_path="uzbek_train_morpho_v2.txt"):
        self.count(path)
        with open(path, encoding="utf-8") as fi, open(seg_path, "w", encoding="utf-8") as fo:
            for line in fi:
                fo.write(self.pre(line.rstrip("\n")) + "\n")
        tok = Tokenizer(models.Unigram())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(SEP, behavior="removed"),
            pre_tokenizers.Split(Regex(PRETOK_RE), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tok.decoder = decoders.ByteLevel()
        tok.train([seg_path], trainers.UnigramTrainer(vocab_size=self.vocab_size, unk_token="<unk>",
                  special_tokens=["<unk>", "<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        self.tok = tok
        return self

    def encode(self, text): return self.tok.encode(self.pre(text)).ids
    def pieces(self, text): return [t.replace("Ġ", " ") for t in self.tok.encode(self.pre(text)).tokens]
    def decode(self, ids): return self.tok.decode(ids)

class MorphoViterbi:
    """Minimum-token decoding over a trained Unigram vocabulary with morphological tie-breaking."""
    def __init__(self, unigram_tok, freq, morph_weight=0.0, min_stem_len=3, min_stem_freq=20):
        self.tok = unigram_tok
        mdl = json.loads(unigram_tok.to_str())["model"]
        self.unk = mdl.get("unk_id", 0)
        self.p2id = {p: i for i, (p, _) in enumerate(mdl["vocab"])}
        self.score = {p: s for p, s in mdl["vocab"]}
        self.maxlen = max(map(len, self.p2id)); self.freq = freq; self.w = morph_weight
        self.msl, self.msf = min_stem_len, min_stem_freq; self._c = {}

    def bounds(self, piece):
        b = set()
        for m in WORD_RE.finditer(piece):
            b.update((m.start(), m.end())); stem = m.group(0).lower()
            if len(stem) > 4:
                for pat in LAYERS:
                    mm = pat.search(stem)
                    if mm and len(stem[:mm.start()]) >= self.msl and self.freq.get(stem[:mm.start()], 0) >= self.msf:
                        stem = stem[:mm.start()]; b.add(m.start() + len(stem))
        return b

    def _enc(self, piece):
        if piece in self._c:
            return self._c[piece]
        n, bd, INF = len(piece), self.bounds(piece), (math.inf, 0.0, 0.0)
        best, back = [INF] * (n + 1), [None] * (n + 1); best[0] = (0.0, 0.0, 0.0)
        for j in range(n):
            if best[j][0] == math.inf:
                continue
            bj = best[j]
            for k in range(j + 1, min(n, j + self.maxlen) + 1):
                sub = piece[j:k]; pid = self.p2id.get(sub)
                if pid is None:
                    continue
                a = 1.0 if (k < n and k in bd) else 0.0
                cand = (bj[0] + 1 - self.w * a, bj[1], bj[2] - self.score[sub]) if self.w > 0 \
                    else (bj[0] + 1, bj[1] - a, bj[2] - self.score[sub])
                if cand < best[k]:
                    best[k], back[k] = cand, (j, pid)
            if back[j + 1] is None and best[j + 1] == INF:
                best[j + 1], back[j + 1] = (bj[0] + 1, bj[1], bj[2] + 100.0), (j, self.unk)
        ids, strs, i = [], [], n
        while i > 0:
            j, pid = back[i]; ids.append(pid); strs.append(piece[j:i]); i = j
        self._c[piece] = (ids[::-1], strs[::-1])
        return self._c[piece]

    def _pre(self, text): return self.tok.pre_tokenizer.pre_tokenize_str(text)
    def encode(self, t): return [i for p, _ in self._pre(t) for i in self._enc(p)[0]]
    def pieces(self, t): return [s for p, _ in self._pre(t) for s in self._enc(p)[1]]
    def decode(self, ids): return self.tok.decode(ids)

def lab(V):
    return f"{V // 1000}k" if V >= 1000 else str(V)

def hf(tok):
    return dict(encode=lambda t: tok.encode(t).ids, pieces=lambda t: tok.encode(t).tokens,
                decode=tok.decode)

def multilingual():
    out = {}
    try:
        import tiktoken
        for n, e in (("GPT-4 (cl100k_base)", "cl100k_base"), ("GPT-4o (o200k_base)", "o200k_base")):
            enc = tiktoken.get_encoding(e)
            out[n] = dict(encode=enc.encode, pieces=lambda t, enc=enc: [enc.decode([i]) for i in enc.encode(t)],
                          decode=enc.decode)
        from transformers import AutoTokenizer
        for n, r in (("LLaMA-3 (128k BPE)", "NousResearch/Meta-Llama-3-8B"), ("Qwen-2.5 (152k BPE)", "Qwen/Qwen2.5-7B")):
            t = AutoTokenizer.from_pretrained(r)
            out[n] = dict(encode=lambda s, t=t: t.encode(s, add_special_tokens=False), pieces=t.tokenize,
                          decode=lambda ids, t=t: t.decode(ids))
    except Exception as e:  # offline: multilingual baselines are skipped, not faked
        print("multilingual tokenizers skipped:", type(e).__name__)
    return out

# --------------------------------------------------------------------------- MODULE 4: metrics + statistics
EVAL_WORD_RE = re.compile(r"\b\w+(?:'\w+)?\b")

def per_line_counts(m, lines):
    """tokens, words, bytes, split-words per line (lets us bootstrap over lines)."""
    cache, rows = {}, []
    for line in lines:
        words = EVAL_WORD_RE.findall(line)
        sw = 0
        for w in words:
            if w not in cache:
                cache[w] = len(m["encode"](w))
            sw += cache[w] > 1
        rows.append((len(m["encode"](line)), len(words), len(line.encode("utf-8")), sw))
    return np.array(rows, dtype=float)

def intrinsic(name, m, lines, n_boot=1000):
    t0 = time.perf_counter(); A = per_line_counts(m, lines); el = time.perf_counter() - t0
    T, W, B, S = A.sum(0)
    rng = np.random.default_rng(SEED); fs, cs = [], []
    for _ in range(n_boot):
        s = A[rng.integers(0, len(A), len(A))].sum(0); fs.append(s[0] / s[1]); cs.append(s[2] / s[0])
    rt = np.mean([m["decode"](m["encode"](l)).strip() == l.strip() for l in lines[:1000]]) * 100
    return {"Tokenizer": name, "Total tokens": int(T), "Fertility": T / W,
            "Fertility 95% CI": "[%.3f, %.3f]" % tuple(np.percentile(fs, [2.5, 97.5])),
            "Compression B/T": B / T, "Compression 95% CI": "[%.3f, %.3f]" % tuple(np.percentile(cs, [2.5, 97.5])),
            "Continued words %": 100 * S / W, "Round-trip %": rt, "Lines/s": len(lines) / el}

DEFAULT_GOLD = ["maktab+lar+imiz+da+gi+lar+dan+mi+siz", "kitob+xon+lar+imiz+ning", "universitet+imiz+da+gi",
    "o'qituvchi+lar+imiz+ga", "texnologiya+lar+i+ning", "tadqiqot+chi+lar+imiz+dan", "rivojlan+ayotgan+lig+i+ni",
    "boshqar+uvchi+lar+imiz", "axborot+lash+tir+ish+ning", "kompyuter+lash+tir+il+gan", "talaba+lar+imiz+ning",
    "ishla+yotgan+lar+dan+miz", "qurilish+lar+imiz+da", "bog'+lar+imiz+da+gi+lar+ga", "davlat+lar+aro",
    "bilim+don+lar+imiz+dan", "shahar+lar+imiz+ning", "do'st+lar+imiz+niki+da", "til+shunos+lar+imiz+ning",
    "dastur+chi+lar+imiz+ga"]

def morph_details(name, pieces_fn, gold):
    rows = []
    for seg in gold:
        parts = seg.split("+"); word = "".join(parts); stem = parts[0]
        G, pos = set(), 0
        for p in parts[:-1]:
            pos += len(p); G.add(pos)
        toks = [p.replace("Ġ", "").replace("▁", "").strip() for p in pieces_fn(word)]
        toks = [t for t in toks if t]
        assert "".join(toks).lower() == word.lower(), (word, toks)
        B, pos = set(), 0
        for t in toks[:-1]:
            pos += len(t); B.add(pos)
        rows.append(dict(Tokenizer=name, word=word, tokens=" | ".join(toks),
                         strict=int(toks[0].lower() == stem.lower()),
                         boundary=int(len(stem) in B or len(stem) == len(word)),
                         tp=len(B & G), n_pred=len(B), n_gold=len(G)))
    return pd.DataFrame(rows)

def agg(d):
    tp, npd, ng = d.tp.sum(), d.n_pred.sum(), d.n_gold.sum()
    P = tp / npd if npd else 0.0; R = tp / ng if ng else 0.0
    return {"Strict": 100 * d.strict.mean(), "Boundary": 100 * d.boundary.mean(), "P": 100 * P, "R": 100 * R,
            "F1": 100 * (2 * P * R / (P + R) if P + R else 0.0)}

def morph_table(details, n_boot=2000):
    out = []
    for name, d in details.groupby("Tokenizer", sort=False):
        d = d.reset_index(drop=True); a = agg(d); rng = np.random.default_rng(SEED)
        bs = pd.DataFrame([agg(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)])
        out.append({"Tokenizer": name, **{k: "%.1f [%.1f, %.1f]" % (v, *np.percentile(bs[k], [2.5, 97.5]))
                                          for k, v in a.items()}})
    return pd.DataFrame(out)

def paired(details, a, b, n_boot=10000):
    from scipy.stats import binomtest
    A = details[details.Tokenizer == a].reset_index(drop=True); B = details[details.Tokenizer == b].reset_index(drop=True)
    rng = np.random.default_rng(SEED); res = []
    for k in ("F1", "Strict"):
        pt = agg(A)[k] - agg(B)[k]; ds = []
        for _ in range(n_boot):
            ix = rng.integers(0, len(A), len(A)); ds.append(agg(A.iloc[ix])[k] - agg(B.iloc[ix])[k])
        ds = np.array(ds); p = max(2 * min((ds <= 0).mean(), (ds >= 0).mean()), 2 / n_boot)
        res.append(dict(A=a, B=b, metric=k, diff=pt, lo=np.percentile(ds, 2.5), hi=np.percentile(ds, 97.5), p=min(p, 1)))
    w, l = int((A.strict > B.strict).sum()), int((A.strict < B.strict).sum())
    res.append(dict(A=a, B=b, metric="Strict sign test", diff=w - l, lo=w, hi=l,
                    p=binomtest(w, w + l, 0.5).pvalue if w + l else 1.0))
    return res

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, ix in enumerate(o):
        run = max(run, min(1, (len(p) - i) * p[ix])); adj[ix] = run
    return adj

# --------------------------------------------------------------------------- MODULES 5-8: experiments, tables, figures, ablation
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["paragraph", "article"], default="paragraph")
    ap.add_argument("--vocab", type=int, nargs="+", default=[32000])
    ap.add_argument("--keep", type=int, nargs="+", default=[20000])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.3, 0.6, 1.0])
    ap.add_argument("--eval_lines", type=int, default=10000)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    setup()
    _, test = load_corpus(a.split, a.demo)
    lines = [l for l in test if l.strip()][:a.eval_lines]
    gold = DEFAULT_GOLD if not a.gold else [l.strip() for l in open(a.gold, encoding="utf-8") if "+" in l]
    print(f"evaluation lines {len(lines):,} | gold words {len(gold)}")
    vocab_main = 32000 if 32000 in a.vocab else a.vocab[0]
    if a.demo:  # tiny corpus cannot support 32k pieces
        a.vocab, vocab_main, a.keep = [800], 800, [50]
    models_, rows, details = {}, [], []
    models_.update(multilingual())
    for V in a.vocab:
        bpe = train_bpe("uzbek_train.txt", V); uni = train_unigram("uzbek_train.txt", V)
        models_[f"Uzbek-BPE ({lab(V)})"] = hf(bpe); models_[f"Uzbek-Unigram ({lab(V)})"] = hf(uni)
        for K in a.keep:
            mv2 = UzbekMorphoV2(V, K, min_stem_freq=2 if a.demo else 20).train("uzbek_train.txt")
            models_[f"Morpho v2 ({lab(V)}, keep={K})"] = dict(encode=mv2.encode, pieces=mv2.pieces, decode=mv2.decode)
        if V == vocab_main:
            for w in a.weights:
                mv = MorphoViterbi(uni, mv2.freq, w, min_stem_freq=2 if a.demo else 20)
                models_[f"Morpho-Viterbi (w={w})"] = dict(encode=mv.encode, pieces=mv.pieces, decode=mv.decode)
    models_["Character-level (reference)"] = dict(encode=lambda t: list(t.encode("utf-8")), pieces=list,
                                                  decode=lambda ids: bytes(ids).decode("utf-8", "ignore"))
    for name, m in models_.items():
        print("evaluating", name)
        rows.append(intrinsic(name, m, lines))
        details.append(morph_details(name, m["pieces"], gold))
    det = pd.concat(details, ignore_index=True)
    ti = pd.DataFrame(rows); tm = morph_table(det)
    tag = "_DEMO" if a.demo else ""
    ti.round(3).to_csv(f"{OUT}/table_intrinsic{tag}.csv", index=False)
    tm.to_csv(f"{OUT}/table_morph_ci{tag}.csv", index=False); det.to_csv(f"{OUT}/morph_details{tag}.csv", index=False)
    # paired tests: main Morpho v2 against both monolingual baselines
    K0 = a.keep[0] if 20000 not in a.keep else 20000; s = lab(vocab_main)
    pr = []
    for b in (f"Uzbek-Unigram ({s})", f"Uzbek-BPE ({s})"):
        pr += paired(det, f"Morpho v2 ({s}, keep={K0})", b)
    pr = pd.DataFrame(pr); pr["p_holm"] = holm(pr.p); pr.to_csv(f"{OUT}/table_paired{tag}.csv", index=False)
    print(ti.round(3).to_string(index=False)); print(tm.to_string(index=False)); print(pr.round(4).to_string(index=False))
    # figure: efficiency vs morphological alignment
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f1 = {r.Tokenizer: float(r.F1.split()[0]) for r in tm.itertuples()}
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for r in ti.itertuples():
        if r.Tokenizer in f1 and "Character" not in r.Tokenizer:
            ax.plot(r.Fertility, f1[r.Tokenizer], "o", ms=6); ax.annotate(r.Tokenizer, (r.Fertility, f1[r.Tokenizer]), fontsize=6)
    ax.set_xlabel("Fertility [tokens/word]"); ax.set_ylabel("Boundary F1 [%]")
    if a.demo: ax.set_title("[DEMO - synthetic data]", fontsize=8)
    fig.savefig(f"{OUT}/figure_tradeoff{tag}.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("done ->", OUT)

if __name__ == "__main__":
    main()
