import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from src.qa.data import build_corpus, load_squad
from src.qa.evaluate import context_length_bin, exact_match, f1_score, save_json
from src.qa.preprocess import normalize_answer, question_type, span_entity_label, split_sentences
from src.qa.retriever import BM25Retriever

MODELS = {
    "baseline": "results/baseline_predictions.json",
    "distilbert": "results/reader_distilbert-base-uncased-squad_predictions.json",
    "bert": "results/reader_bert-base-uncased-squad_predictions.json",
}

ERROR_CATEGORIES = ["too_long", "too_short", "partial_overlap", "wrong_span_same_sentence", "wrong_sentence"]


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def best_truth(prediction, truths):
    return max(truths, key=lambda t: (f1_score(prediction, t), -len(t)))


def sentence_index(sentences, char_start):
    for i, (start, end, _) in enumerate(sentences):
        if start <= char_start < end:
            return i
    return -1


def build_table(dataset, predictions):
    rows = []
    for example in dataset:
        truths = example["answers"]["text"]
        row = {
            "id": example["id"],
            "title": example["title"],
            "question": example["question"],
            "answers": " | ".join(dict.fromkeys(truths)),
            "question_type": question_type(example["question"]),
            "context_length": context_length_bin(example["context"]),
            "answer_tokens": len(normalize_answer(truths[0]).split()),
        }
        for name, preds in predictions.items():
            prediction = preds[example["id"]]
            row[f"{name}_pred"] = prediction
            row[f"{name}_em"] = max(exact_match(prediction, t) for t in truths)
            row[f"{name}_f1"] = max(f1_score(prediction, t) for t in truths)
        rows.append(row)
    return pd.DataFrame(rows)


def categorize_error(prediction, truth, context, truth_starts):
    pred_norm, truth_norm = normalize_answer(prediction), normalize_answer(truth)
    if truth_norm and truth_norm in pred_norm:
        return "too_long"
    if pred_norm and pred_norm in truth_norm:
        return "too_short"
    if f1_score(prediction, truth) > 0:
        return "partial_overlap"
    # predictions are stored as text, so the span is located by its first occurrence in the context
    pred_start = context.find(prediction)
    sentences = split_sentences(context)
    pred_sentence = sentence_index(sentences, pred_start) if pred_start >= 0 else -1
    truth_sentences = {sentence_index(sentences, s) for s in truth_starts}
    return "wrong_span_same_sentence" if pred_sentence in truth_sentences else "wrong_sentence"


def entity_label(doc, text):
    start = doc.text.find(text)
    if start < 0 or not text:
        return "NOT_FOUND"
    entities = [(e.start_char, e.end_char, e.label_) for e in doc.ents]
    return span_entity_label(start, start + len(text), entities)


def analyze_errors(table, dataset, model, nlp):
    by_id = {e["id"]: e for e in dataset}
    errors = table[table[f"{model}_em"] == 0]
    contexts = [by_id[i]["context"] for i in errors["id"]]
    records = []
    for qid, prediction, doc in zip(errors["id"], errors[f"{model}_pred"], nlp.pipe(contexts, batch_size=64)):
        example = by_id[qid]
        truth = best_truth(prediction, example["answers"]["text"])
        truth_starts = [s for t, s in zip(example["answers"]["text"], example["answers"]["answer_start"]) if t == truth]
        pred_label, truth_label = entity_label(doc, prediction), entity_label(doc, truth)
        records.append({
            "id": qid,
            "auto_category": categorize_error(prediction, truth, example["context"], truth_starts),
            "closest_answer": truth,
            "pred_entity": pred_label,
            "answer_entity": truth_label,
            "same_entity_type": pred_label == truth_label,
        })
    return errors.merge(pd.DataFrame(records), on="id")


def model_overlap(table):
    correct = table[[f"{m}_em" for m in MODELS]].astype(bool)
    patterns = correct.apply(lambda r: "+".join(m for m, ok in zip(MODELS, r) if ok) or "none", axis=1)
    return patterns.value_counts().to_dict()


def pipeline_error_sources(pipeline_predictions, distil_gold_predictions, dataset, k, cache_dir):
    paragraphs, question_to_paragraph = build_corpus(load_squad("validation", cache_dir=cache_dir))
    retriever = BM25Retriever(paragraphs)
    questions = list(dataset["question"])
    scores = retriever.score(questions)
    order = np.argsort(-scores, axis=1, kind="stable")

    rows = []
    for example, row in zip(dataset, order):
        gold_id = question_to_paragraph[example["id"]]
        truths = example["answers"]["text"]
        gold_rank = int(np.where(row == gold_id)[0][0]) + 1
        top_titles = [paragraphs[i]["title"] for i in row[:k]]
        pipe_pred = pipeline_predictions[example["id"]]
        gold_pred = distil_gold_predictions[example["id"]]
        pipe_em = max(exact_match(pipe_pred, t) for t in truths)
        gold_em = max(exact_match(gold_pred, t) for t in truths)
        if pipe_em:
            source = "correct"
        elif gold_rank > k:
            source = "retriever_miss"
        elif not gold_em:
            source = "reader_error"
        else:
            source = "wrong_paragraph_chosen"
        rows.append({
            "id": example["id"],
            "question": example["question"],
            "title": example["title"],
            "answers": " | ".join(dict.fromkeys(truths)),
            "question_type": question_type(example["question"]),
            "gold_rank": gold_rank,
            "gold_article_in_top_k": example["title"] in top_titles,
            "pipeline_pred": pipe_pred,
            "pipeline_em": pipe_em,
            "pipeline_f1": max(f1_score(pipe_pred, t) for t in truths),
            "gold_paragraph_pred": gold_pred,
            "gold_paragraph_em": gold_em,
            "source": source,
        })
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Error analysis: per-example table, error categories, pipeline error sources")
    parser.add_argument("--split", default="validation", choices=["validation"])
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--model", default="bert", choices=list(MODELS), help="model whose errors are categorized")
    parser.add_argument("--pipeline-predictions", default="results/pipeline_bm25_distilbert-base-uncased-squad_top10_predictions.json")
    parser.add_argument("--pipeline-k", type=int, default=10)
    parser.add_argument("--pipeline-samples", type=int, default=500, help="same subset as src.qa.pipeline")
    parser.add_argument("--sample-size", type=int, default=50, help="errors sampled for manual labeling")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/error_analysis")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset = load_squad(args.split, cache_dir=args.cache_dir)
    predictions = {name: load_predictions(path) for name, path in MODELS.items()}

    table = build_table(dataset, predictions)
    table.to_csv(out / "examples.csv", index=False)
    print(f"examples: {len(table)}")

    nlp = spacy.load(args.spacy_model, disable=["lemmatizer"])
    errors = analyze_errors(table, dataset, args.model, nlp)
    errors.to_csv(out / f"errors_{args.model}.csv", index=False)
    print(f"{args.model} errors: {len(errors)}")

    sample = errors.sample(n=min(args.sample_size, len(errors)), random_state=args.seed)
    by_id = {e["id"]: e for e in dataset}
    sample = sample.assign(context=[by_id[i]["context"] for i in sample["id"]])
    sample.to_csv(out / f"errors_{args.model}_sample.csv", index=False)

    pipe_dataset = load_squad(args.split, args.pipeline_samples, args.seed, args.cache_dir)
    pipeline = pipeline_error_sources(
        load_predictions(args.pipeline_predictions), predictions["distilbert"], pipe_dataset, args.pipeline_k, args.cache_dir,
    )
    pipeline.to_csv(out / f"pipeline_top{args.pipeline_k}.csv", index=False)

    summary = {
        "model": args.model,
        "errors": len(errors),
        "auto_categories": Counter(errors["auto_category"]).most_common(),
        "same_entity_type_share": round(100 * float(errors["same_entity_type"].mean()), 2),
        "model_overlap_em": model_overlap(table),
        "pipeline": {
            "k": args.pipeline_k,
            "questions": len(pipeline),
            "sources": pipeline["source"].value_counts().to_dict(),
        },
        "seconds": round(time.time() - t0),
    }
    save_json(summary, out / "summary.json")
    for name, count in summary["auto_categories"]:
        print(f"  {name:<26} {count:5d}  ({100 * count / len(errors):.1f}%)")
    print(f"pipeline sources (top-{args.pipeline_k}): {summary['pipeline']['sources']}")
    print(f"saved to {out}/ ({summary['seconds']}s)")


if __name__ == "__main__":
    main()
