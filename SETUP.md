# Setup

## Requirements
- Python 3.10 or newer
- A GPU is strongly recommended (we used Duke OnDemand). Retrieval runs on CPU but slowly. The language model needs a GPU.
- About 10 GB of free disk space for the trial collection and models.

## 1. Clone and install
    git clone https://github.com/lydiajung/cs372final.git
    cd cs372final
    pip install -r requirements.txt

## 2. Data
No manual download is needed. The first time the code runs:
- `ir_datasets` downloads the TREC Clinical Trials 2021 topics and qrels, the 2022 topics, and the ClinicalTrials.gov trial collection (several GB, cached in `~/.ir_datasets`).
- The 2022 qrels are downloaded from NIST (https://trec.nist.gov/data/trials/qrels2022.txt) into `data/raw/` (gitignored).

## 3. Models
- **LoRA eligibility adapter:** already in the repo at `models/lora_Qwen2.5-1.5B-Instruct_r16_lr0.0002`. The base model (Qwen/Qwen2.5-1.5B-Instruct) downloads from Hugging Face automatically.
- **Fine-tuned cross-encoder (about 90 MB, not in the repo because of its size):** download `cross_encoder_trialmatch.zip` from https://drive.google.com/file/d/1Cvftmum0bC9-YoeHAIQFRAw7zV6ygKIi/view?usp=sharing, put it in the repo folder and unzip it:

      unzip cross_encoder_trialmatch.zip

  This should create `models/cross_encoder_trialmatch/`. You can also retrain it by running `notebooks/04_rerank.ipynb`. Without it, everything still runs, but retrieval uses only the hybrid ranking and prints a warning.
- MiniLM and the other embedding models download from Hugging Face automatically.

## 4. Run
All commands are run from the repository root.

Search from the terminal (prints the top 10 trials):

    python -m src.retrieval.retrieve "58 year old woman with type 2 diabetes and stage 3 kidney disease"

The first run embeds all ~26,000 trials, which takes a few minutes on a GPU. The embeddings are cached in `data/raw/embeddings/`, so later runs are fast.

Web app:

    USE_HUB_KERNELS=NO python -u -m src.app.app --share

Loading the models takes a few minutes. `--share` prints a temporary public gradio.live link, which you need on OnDemand because the GPU node can't be reached from your browser directly.

Tests (use small fake models, run offline in a few seconds):

    python -m pytest tests/ -q

## 5. Reproduce the results
- **Retrieval:** run `notebooks/01_tfidf_baseline.ipynb` through `05_analysis.ipynb` in order. Each one saves its runs to `data/results/`, which the next one reads.
- **Eligibility:** see `docs/eligibility_iterations.md` for the command behind each row of the results table.
- **End to end:** `python -m src.eligibility.end_to_end` (GPU), or `python -m src.eligibility.end_to_end --metrics-only` to recompute the table from the saved scores.