# Lawyer assistant (assessment prototype)

Runs locally on CPU with no paid APIs. Tested on: Darwin 13.7.8 x86_64, 9 GB RAM, CPU only.

## Data
Unzip the supplied Applied_AI_Student_Pack and copy these code files into that folder, next to `data/`.

## Install (macOS, Miniforge)
    conda create -n vaidh python=3.11 tesseract -y
    conda activate vaidh
    pip install -r requirements.txt
    mkdir -p tessdata
    curl -L -o tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata
    curl -L -o tessdata/hin.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/main/hin.traineddata

Models download from Hugging Face on first use (bge-small, MiniLM reranker, DistilBERT).

## Prepare, train and evaluate (run in this order)
    python task1.py            # extraction, OCR score
    python search.py build     # index (1700.8 s on the test machine)
    python search.py eval      # Sparse, Dense, Hybrid
    python train_roles.py      # about 1.5 hours on the test machine
    python train_reranker.py   # both ablation runs; uses artifacts/task3/pairs_checked.jsonl
    python matters.py          # comparison, claims, minutes, latency, failure demo
    python graph.py            # knowledge graph

## Run the app
    streamlit run app.py

Reset the demo: stop the app, delete `artifacts/task5/trace.jsonl`, and start it again.

Model weights are not in the ZIP; the two training scripts above reproduce them (both reranker
configurations are saved under `models/`). Seeds are fixed; small numeric differences are possible.

## AI help and labels
Code was written with AI help (Claude). Reranker pairs: drafted with AI; 9 of 64 checked
by me, 55 labelled by AI. `review_pairs.py` is the manual review tool and
`apply_labels.py` recreates the label file. See REPORT.pdf for results and unfinished work.
