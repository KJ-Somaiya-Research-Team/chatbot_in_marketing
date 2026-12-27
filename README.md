# Support RAG

A support assistant that answers questions from 6,221 Wix help-centre articles and links to the articles it used. If the articles don't cover a question, it is told to say so and suggest a human agent.

Developed by Sahil Singh and Umesh Menariya, K. J. Somaiya Institute of Management.

## Results

Retrieval was measured on 200 expert-written questions from [WixQA](https://huggingface.co/datasets/Wix/WixQA). Setups were compared on a separate set of 200 questions, and the best one there, fine-tuned dense search, is what the app uses.

| Setup | Recall@5 | MRR@10 | nDCG@10 | p95 latency |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | 0.521 | 0.405 | 0.442 | 2 ms |
| Dense, base model | 0.666 | 0.510 | 0.555 | 14 ms |
| **Dense, fine-tuned** | **0.693** | **0.583** | **0.619** | **14 ms** |
| Hybrid, base model | 0.663 | 0.508 | 0.547 | 16 ms |
| Hybrid, fine-tuned | 0.682 | 0.548 | 0.583 | 16 ms |
| Hybrid + reranker, base model | 0.603 | 0.469 | 0.524 | 597 ms |
| Hybrid + reranker, fine-tuned | 0.626 | 0.481 | 0.527 | 636 ms |

Latency covers retrieval only, one question at a time, on a Ryzen 7 9800X3D CPU.

- Fine-tuning raised MRR@10 by 0.073 (95% CI 0.028 to 0.119). The Recall@5 gain of 0.027 is within noise (95% CI -0.020 to 0.075). The main effect is that the right article appears higher in the list.
- Adding BM25 did not help. BM25 is much weaker on these questions, so fusing it with dense search pulls good results down.
- The reranker made results worse and took far longer. It is a small model trained on web search queries, which may not suit help-centre questions.

Confidence intervals for every setup are in [`results/test.json`](results/test.json).

## How it works

1. Articles are split along their HTML headings into passages of up to 200 words. Each passage keeps its article title and heading.
2. The question is embedded and compared with all 33,627 passages. An exact search over a matrix this size takes milliseconds, so there is no vector database.
3. The best passage from each of the top five articles goes to Gemini, which must answer from them and cite them by number.
4. The app declines if the best match is very weak, if Gemini reports that the sources don't answer the question, or if the answer cites no valid source.

### Fine-tuning

`BAAI/bge-small-en-v1.5` was trained for one epoch on 6,221 synthetic questions. Each came with a passage from the correct article and a BM25 hard negative: a passage from another article that shares its keywords. Training took 36 minutes on the CPU.

### Declining

The first plan was to decline whenever the retrieval score was low. To test it, I removed the correct articles and checked whether scores dropped. They barely did (AUROC 0.589, where 0.5 is chance), because related articles still score well. On the tuning set, the best cut-off would have refused 46% of answerable questions.

The score is now only a loose filter for off-topic questions. It wrongly refuses 3.5% of the expert questions, and catches just 4.5% when the correct articles are missing. Harder cases depend on Gemini.

## Limitations

- Answer quality and Gemini's ability to decline have not been measured. `ml/sample_answers.py` saves 30 answers for checking by hand.
- Training questions were generated from the same articles used in the evaluation. No evaluation question appears in the training set, but results on a new set of articles could be lower.
- Some articles may answer a question without being labelled as correct, which would make the scores and the decline test look worse than they are.
- Each question is answered on its own, with no conversation memory.

## Run it

Needs Python 3.12 and Node.js. On macOS or Linux, use `source backend/venv/bin/activate` and `cp`.

```powershell
python -m venv backend\venv
backend\venv\Scripts\activate
pip install -r backend\requirements.txt

python ml\prepare_data.py
mkdir artifacts
python ml\build_index.py BAAI/bge-small-en-v1.5 artifacts\base.npy
python ml\train_embedder.py
python ml\build_index.py artifacts\embedder artifacts\tuned.npy

copy backend\.env.example backend\.env   # then add your Gemini API key
cd backend
uvicorn main:app --port 8080
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

To run the tests: `pytest backend/tests`. To repeat the evaluation: `python ml/evaluate.py dev`, then `python ml/evaluate.py test`.

## Data and licence

WixQA is released by Wix.com AI Research under the MIT License ([paper](https://arxiv.org/abs/2505.08643)). This code is also under the MIT License.
