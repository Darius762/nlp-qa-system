import argparse
import html
import os
import time
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import gradio as gr

from src.qa.baseline import build_baseline
from src.qa.data import build_corpus, load_squad
from src.qa.pipeline import OpenDomainQA
from src.qa.reader import QAReader
from src.qa.retriever import BM25Retriever

READERS = {
    "DistilBERT": "dariurs/distilbert-base-uncased-squad",
    "BERT-base": "dariurs/bert-base-uncased-squad",
}
BASELINE = "Baseline (TF-IDF + NER)"
PASSAGE_STYLE = "line-height:1.7;font-size:15px;white-space:pre-wrap;word-break:normal;overflow-wrap:break-word;padding:4px 2px"
MARK_STYLE = "background:#cce3fd;border-radius:4px;padding:1px 4px;font-weight:600"

PASSAGE_EXAMPLE_TITLES = ["Super_Bowl_50", "Normans", "Amazon_rainforest", "Nikola_Tesla"]
CUSTOM_EXAMPLE = (
    "The University of Craiova is a public university in Craiova, Romania, founded in 1947. "
    "The Faculty of Automation, Computers and Electronics is one of its largest faculties and offers "
    "bachelor, master and doctoral programs in computer science and engineering.",
    "When was the University of Craiova founded?",
)
OPEN_DOMAIN_EXAMPLES = [
    "Which NFL team won Super Bowl 50?",
    "When did Nikola Tesla die?",
    "What percentage of the Amazon rainforest is in Brazil?",
    "Who was the leader of the Normans in the conquest of England?",
    "What river flows through Warsaw?",
    "Who founded the Yuan dynasty?",
    "What is the capital of Kenya?",
]


@lru_cache(maxsize=None)
def get_reader(name):
    return QAReader(READERS[name])


@lru_cache(maxsize=1)
def get_baseline(cache_dir):
    baseline, nlp, _ = build_baseline(cache_dir)
    return baseline, nlp


def highlight(text, start, end):
    if end <= start:
        body = html.escape(text)
    else:
        body = (
            html.escape(text[:start])
            + f'<mark style="{MARK_STYLE}">{html.escape(text[start:end])}</mark>'
            + html.escape(text[end:])
        )
    return f'<div style="{PASSAGE_STYLE}">{body}</div>'


def build_app(args):
    t0 = time.time()
    validation = load_squad("validation", cache_dir=args.cache_dir)
    paragraphs, _ = build_corpus(validation)
    retriever = BM25Retriever(paragraphs)
    titles = sorted({p["title"] for p in paragraphs})
    print(f"bm25 index over {len(paragraphs)} paragraphs ({time.time() - t0:.0f}s)")

    passage_examples = []
    for title in PASSAGE_EXAMPLE_TITLES:
        example = next(e for e in validation if e["title"] == title)
        passage_examples.append([example["context"], example["question"], "DistilBERT"])
    passage_examples.append([*CUSTOM_EXAMPLE, "DistilBERT"])

    def answer_passage(context, question, model_name):
        if not context.strip() or not question.strip():
            raise gr.Error("Please enter a passage and a question.")
        t = time.time()
        if model_name == BASELINE:
            baseline, nlp = get_baseline(args.cache_dir)
            result = baseline.answer(question, context, nlp(context))
            start, end = result["start"], result["start"] + len(result["answer"])
            details = f"method: {result['method']}, sentence {result['sentence'] + 1}"
        else:
            result = get_reader(model_name).answer(question, context)
            start, end = result["start"], result["end"]
            details = f"reader score: {result['score']:.2f}"
        details += f" | {model_name} | {time.time() - t:.2f} s"
        return result["answer"], details, highlight(context, start, end)

    def answer_open_domain(question, top_k, model_name):
        if not question.strip():
            raise gr.Error("Please enter a question.")
        t = time.time()
        pipeline = OpenDomainQA(retriever, get_reader(model_name), int(top_k))
        result = pipeline.answer(question)
        details = (
            f"from paragraph #{result['rank']} ({result['title'].replace('_', ' ')}) | "
            f"reader score {result['score']:.2f} | {model_name}, top-{int(top_k)} | {time.time() - t:.2f} s"
        )
        rows = [
            [c["rank"], c["title"].replace("_", " "), round(c["retriever_score"], 2), round(c["score"], 2), c["answer"]]
            for c in result["candidates"]
        ]
        return result["answer"], details, highlight(result["context"], result["start"], result["end"]), rows

    with gr.Blocks(title="QA System — SQuAD") as demo:
        gr.Markdown(
            "# Extractive Question Answering (SQuAD v1.1)\n"
            "BERT readers fine-tuned on SQuAD v1.1 (DistilBERT: EM 77.6 / F1 85.6; BERT-base: EM 81.2 / F1 88.5), "
            "a classical TF-IDF + spaCy NER baseline and a BM25 retriever for questions without a passage."
        )

        with gr.Tab("Given passage"):
            with gr.Row():
                with gr.Column(scale=3):
                    context_in = gr.Textbox(label="Passage", lines=10)
                    question_in = gr.Textbox(label="Question")
                    model_in = gr.Dropdown([*READERS, BASELINE], value="DistilBERT", label="Model")
                    passage_button = gr.Button("Answer", variant="primary")
                with gr.Column(scale=2):
                    passage_answer = gr.Textbox(label="Answer")
                    passage_details = gr.Textbox(label="Details")
            gr.Markdown("**Answer in the passage**")
            passage_highlight = gr.HTML()
            gr.Examples(passage_examples, inputs=[context_in, question_in, model_in], label="Examples")
            passage_button.click(
                answer_passage,
                inputs=[context_in, question_in, model_in],
                outputs=[passage_answer, passage_details, passage_highlight],
                api_name="answer_passage",
            )

        with gr.Tab("Open-domain"):
            gr.Markdown(
                f"The question is searched with BM25 over {len(paragraphs)} paragraphs from {len(titles)} Wikipedia articles "
                "(SQuAD validation); the reader reads the top-k paragraphs and returns the answer with the highest score."
            )
            with gr.Row():
                with gr.Column(scale=3):
                    open_question_in = gr.Textbox(label="Question")
                    with gr.Row():
                        top_k_in = gr.Slider(1, 10, value=args.top_k, step=1, label="Paragraphs read (k)")
                        open_model_in = gr.Dropdown(list(READERS), value="DistilBERT", label="Reader")
                    open_button = gr.Button("Search and answer", variant="primary")
                with gr.Column(scale=2):
                    open_answer = gr.Textbox(label="Answer")
                    open_details = gr.Textbox(label="Details")
            gr.Markdown("**Paragraph the answer comes from**")
            open_highlight = gr.HTML()
            candidates_out = gr.Dataframe(
                headers=["#", "Article", "BM25 score", "Reader score", "Candidate answer"],
                label="Candidates (top-k paragraphs)",
                interactive=False,
            )
            gr.Examples([[q] for q in OPEN_DOMAIN_EXAMPLES], inputs=[open_question_in], label="Examples")
            with gr.Accordion("Articles in the corpus", open=False):
                gr.Markdown(", ".join(t.replace("_", " ") for t in titles))
            open_button.click(
                answer_open_domain,
                inputs=[open_question_in, top_k_in, open_model_in],
                outputs=[open_answer, open_details, open_highlight, candidates_out],
                api_name="answer_open_domain",
            )
    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Gradio demo for the QA system")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    build_app(args).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
