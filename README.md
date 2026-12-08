# Extractive Question Answering on SQuAD v1.1

Final project for the NLP course (Master, Faculty of Automation, Computers and Electronics, University of Craiova), topic 15: Question Answering System.

Given a question and a passage, the system extracts the answer span from the passage. It is built in four parts, each compared with the previous one:

1. **Classical baseline** (no deep learning): NLTK sentence splitting, TF-IDF cosine similarity (scikit-learn) to pick the sentence, spaCy NER rules on the question type (who -> PERSON, when -> DATE, ...).
2. **BERT reader**: DistilBERT and BERT-base fine-tuned on SQuAD v1.1 (Hugging Face Transformers), predicting answer start/end with a sliding window over long passages.
3. **Retriever**: TF-IDF and BM25 over the 2,067 SQuAD validation paragraphs (48 Wikipedia articles), for questions without a passage.
4. **Open-domain pipeline**: question -> BM25 top-k paragraphs -> reader -> best answer, plus a Gradio demo.

## Results (SQuAD v1.1 validation, 10,570 questions)

The full report (dataset, training, results, error analysis) is in [docs/NLP_QA_System_Documentation.docx](docs/NLP_QA_System_Documentation.docx).

| Model | EM | F1 |
|---|---|---|
| Baseline (TF-IDF + spaCy NER) | 18.98 | 24.68 |
| DistilBERT (fine-tuned) | 77.61 | 85.55 |
| BERT-base (fine-tuned) | **81.22** | **88.54** |

| Retriever | Recall@1 | Recall@5 | Recall@20 |
|---|---|---|---|
| TF-IDF (1-2 grams) | 72.07 | 89.91 | 96.11 |
| BM25 | **75.05** | **91.37** | **96.52** |

Open-domain pipeline (BM25 top-10 + DistilBERT, 500 questions): EM 62.8 / F1 69.8, against EM 74.6 / F1 83.6 when the reader gets the correct paragraph.

Error analysis: 59% of BERT-base errors are boundary errors (answer span too long or too short); in a manually labelled sample of 50 errors, 44% would be accepted by a human. In the pipeline, most errors come from the reader (63%), not from the retriever (16%).

Fine-tuned models on the Hugging Face Hub:
- [dariurs/distilbert-base-uncased-squad](https://huggingface.co/dariurs/distilbert-base-uncased-squad)
- [dariurs/bert-base-uncased-squad](https://huggingface.co/dariurs/bert-base-uncased-squad)

## Installation

Requirements: Python 3.13 (tested on Windows 10, also expected to work on Linux/macOS), Git, internet access on the first run. No GPU is needed.

```bash
git clone https://github.com/Darius762/nlp-qa-system.git
cd nlp-qa-system
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The CPU build of PyTorch is installed first because it is a much smaller download. `requirements.txt` also installs the spaCy model `en_core_web_sm`; the NLTK `punkt_tab` resource is downloaded automatically by the code. `requirements-lock.txt` pins every package to the exact versions used during development.

SQuAD is downloaded on the first run into `data/hf_cache/` (~35 MB) and the models into the Hugging Face cache (~260 MB DistilBERT, ~420 MB BERT-base).

## How to run

All commands run from the repository root, with the virtual environment active. Durations are for a laptop CPU (i5-1135G7).

| Step | Command | Time on CPU |
|---|---|---|
| Demo (web UI) | `python -m app.app`, then open http://127.0.0.1:7860 | ~15 s start; first BERT-base use ~2 min (download) |
| Data loading | `python -m src.qa.data --split validation` | < 1 min |
| Baseline evaluation | `python -m src.qa.baseline` (quick: `--n-samples 200`) | ~1.5 min |
| Reader evaluation | `python -m src.qa.reader --model dariurs/distilbert-base-uncased-squad` (quick: `--n-samples 200`) | ~1 min per 200 questions |
| Retriever evaluation | `python -m src.qa.retriever` | ~45 s |
| Pipeline, one question | `python -m src.qa.pipeline --question "Which NFL team won Super Bowl 50?"` | ~15 s |
| Pipeline evaluation | `python -m src.qa.pipeline --n-samples 500` | ~30 min |
| Error analysis | `python -m src.qa.error_analysis` | ~40 s |

Notebooks (open in VS Code or Jupyter with the `.venv` kernel, then Run All):
- `notebooks/eda.ipynb`: dataset analysis
- `notebooks/results.ipynb`: model comparison, retriever and pipeline figures
- `notebooks/error_analysis.ipynb`: error analysis

The predictions and metrics used in the report are already in `results/`, so the notebooks run without re-evaluating the models.

## Training

Training is not needed to run the project. It was done on Google Colab (T4 GPU) with `notebooks/train_colab.ipynb`, which clones this repository and runs:

```bash
python -m src.qa.train --model-name distilbert-base-uncased --epochs 2 --lr 3e-5 --batch-size 16 \
    --max-length 384 --stride 128 --seed 42 --fp16 --push-to-hub
```

BERT-base uses the same settings with batch size 12. Training took ~29 min (DistilBERT) and ~63 min (BERT-base) on a T4.

## Project structure

```
src/qa/
  data.py            load SQuAD, build the paragraph corpus
  preprocess.py      answer normalization, sentence split, tokenization, question type
  evaluate.py        Exact Match and F1 (official SQuAD definition)
  baseline.py        TF-IDF sentence selection + spaCy NER rules
  reader.py          BERT reader: sliding window, offset mapping, n-best span search
  train.py           fine-tuning with the Hugging Face Trainer
  retriever.py       TF-IDF and BM25 retrievers, Recall@k
  pipeline.py        open-domain QA: retriever + reader
  error_analysis.py  per-example table, error categories, pipeline error sources
app/app.py           Gradio demo
notebooks/           EDA, results, error analysis, Colab training
results/             predictions and metrics
docs/                final documentation (Word) and figures
```
