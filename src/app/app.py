"""TrialMatch web demo (Gradio): type a patient description, get ranked trials.

Written with AI assistance; see ATTRIBUTION.md.

Run on a GPU machine (Duke OnDemand), from the repository root:
    USE_HUB_KERNELS=NO python -u -m src.app.app --share
`--share` prints a temporary public gradio.live link, needed because the GPU
node is not reachable from your browser directly. Without it the app is only
served on the machine itself (http://127.0.0.1:7860).

Needs: the LoRA adapter in models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002,
the partner's reranker in models/cross_encoder_trialmatch (optional: without it
retrieval falls back to the hybrid ranking), and the ir_datasets trial corpus.
"""

from __future__ import annotations

import argparse

from src.app.pipeline import TrialMatchPipeline

ADAPTER = "models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

EXAMPLE_PATIENT = (
    "A 58-year-old woman presents with increasing shortness of breath on exertion and "
    "a dry cough for six months. She has type 2 diabetes treated with metformin. "
    "Pulmonary function tests show a restrictive pattern and chest CT shows bilateral "
    "basal reticulation consistent with idiopathic pulmonary fibrosis. She has never smoked."
)
DISCLAIMER = ("**Research demo, not medical advice.** Labels come from a 1.5B language model "
              "that is right about half the time on balanced test pairs (accuracy 0.52). "
              "Always check the full criteria on ClinicalTrials.gov.")
BADGE = {"eligible": "🟢", "excluded": "🟠", "not_relevant": "⚪"}


def load_pipeline(adapter: str = ADAPTER, model: str = BASE_MODEL) -> TrialMatchPipeline:
    """Load all models once (takes a few minutes the first time)."""
    from src.eligibility.data import PROJECT_ROOT
    from src.eligibility.llm import LocalLLM
    from src.eligibility.zero_shot import LabelScorer
    from src.retrieval.retrieve import TrialRetriever, load_trial_pool

    retriever = TrialRetriever(load_trial_pool())
    scorer = LabelScorer(LocalLLM(model, adapter_path=str(PROJECT_ROOT / adapter)))
    base_llm = LocalLLM(model)   # un-tuned model, for the patient summary and explanations
    return TrialMatchPipeline(retriever, scorer, base_llm)


def results_table(trials: list[dict]) -> list[list]:
    """Rows for the results table shown in the UI."""
    return [[t["rank"], f"{BADGE[t['label']]} {t['label_text']}", f"{t['confidence']:.0%}",
             t["nct_id"], t["title"], t["retrieval_rank"]] for t in trials]


def summary_markdown(result: dict) -> str:
    """Format the extracted patient summary and the step timings as Markdown."""
    s = result["summary"] or {}
    conditions = ", ".join(s.get("conditions") or []) or "none found"
    t = result["timings"]
    return (f"**Patient (extracted by the model):** age {s.get('age', '?')}, sex {s.get('sex', '?')}, "
            f"conditions: {conditions}  \n"
            f"*Retrieval {t['retrieval_s']:.1f} s, eligibility {t['eligibility_s']:.1f} s.*")


def trial_markdown(trial: dict) -> str:
    """Format one trial's title, link, model probabilities and eligibility
    criteria as Markdown for the details panel."""
    p = trial["probs"]
    # Criteria text indents its lines; Markdown would show indented lines as a code box.
    criteria = "\n".join(line.strip() for line in (trial.get("eligibility") or "").splitlines())
    return (f"### {trial['title']}\n"
            f"[{trial['nct_id']}](https://clinicaltrials.gov/study/{trial['nct_id']}) · "
            f"conditions: {trial.get('conditions') or 'not listed'}\n\n"
            f"**Model probabilities:** eligible {p['eligible']:.0%}, excluded {p['excluded']:.0%}, "
            f"not relevant {p['not_relevant']:.0%}\n\n"
            f"**Eligibility criteria**\n\n{criteria[:3000]}")


def build_demo(pipeline: TrialMatchPipeline):
    """Build the Gradio interface (input box, results table, trial details,
    explanation button) around a ready pipeline."""
    import gradio as gr

    with gr.Blocks(title="TrialMatch") as demo:
        state = gr.State({})
        gr.Markdown("# TrialMatch\nFind clinical trials for a patient and estimate eligibility.")
        gr.Markdown(DISCLAIMER)
        patient = gr.Textbox(label="Patient description", lines=6, value=EXAMPLE_PATIENT)
        with gr.Row():
            k = gr.Slider(5, 20, value=10, step=1, label="Trials to show")
            search = gr.Button("Find trials", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(headers=["rank", "eligibility", "confidence", "trial", "title", "retrieval rank"],
                             interactive=False, wrap=True,
                             column_widths=["7%", "17%", "11%", "12%", "41%", "12%"])
        gr.Markdown("*Trials are ordered by expected benefit, 2 × P(eligible) + P(excluded), so a trial "
                    "labelled excluded can sit above one labelled eligible when its chances are close.*")
        choice = gr.Dropdown(label="Show details for trial", choices=[])
        details = gr.Markdown()
        explain_btn = gr.Button("Explain this trial (step-by-step, ~10 s)")
        explanation = gr.Markdown()

        def on_search(text, n):
            """Run the pipeline and fill the summary, table and trial picker."""
            try:
                result = pipeline.run(text, k=int(n))
            except ValueError as err:
                raise gr.Error(str(err))
            ids = [t["nct_id"] for t in result["trials"]]
            first = result["trials"][0] if result["trials"] else None
            return (result, summary_markdown(result), results_table(result["trials"]),
                    gr.update(choices=ids, value=ids[0] if ids else None),
                    trial_markdown(first) if first else "", "")

        def on_choose(result, nct_id):
            """Show the details of the trial picked in the dropdown."""
            trial = next((t for t in result.get("trials", []) if t["nct_id"] == nct_id), None)
            return trial_markdown(trial) if trial else ""

        def on_explain(result, nct_id):
            """Ask the model for a short explanation of the picked trial's label."""
            trial = next((t for t in result.get("trials", []) if t["nct_id"] == nct_id), None)
            if trial is None:
                return "Run a search and pick a trial first."
            return ("*Model-generated reasoning; it can be wrong and does not change the label.*\n\n"
                    + pipeline.explain(result["patient"], trial))

        search.click(on_search, [patient, k], [state, summary, table, choice, details, explanation])
        choice.change(on_choose, [state, choice], details)
        explain_btn.click(on_explain, [state, choice], explanation)
    return demo


def main():
    """Parse command-line options, load the models and launch the app."""
    parser = argparse.ArgumentParser(description="TrialMatch Gradio demo")
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--share", action="store_true", help="print a temporary public gradio.live link")
    args = parser.parse_args()
    demo = build_demo(load_pipeline(args.adapter, args.model))
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
