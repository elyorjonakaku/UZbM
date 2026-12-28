# Uzbek morphological tokenization – code and results

- `revision_experiments.py` – full reproducible pipeline (corpus → BPE/Unigram/Morpho v2/Morpho-Viterbi → metrics → bootstrap tests → CSV + 300 DPI figures). Run in Colab:
  1. `!pip install -q datasets "tokenizers<0.23" tiktoken transformers pandas matplotlib scipy`
  2. upload the script
  3. `!python revision_experiments.py --split paragraph` (reproduces the article), or
     `!python revision_experiments.py --split article --vocab 16000 32000 48000 --keep 5000 20000 50000 --gold gold.tsv`
  `--demo` runs a synthetic smoke test; its numbers are not results.
- `scripts/data_from_notebook.py` – the numbers reported in the article, copied verbatim from the outputs of the original notebook.
- `scripts/analysis.py` – derived values (token ratios, sign tests, Holm correction) → `outputs/table_*.csv`.
- `scripts/figures.py` – Figures 1–4 (PNG 300 DPI + vector PDF).
"# UZbM" 
