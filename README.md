# QuickBite support chatbot (RAG)

A support chatbot for QuickBite, a demo food delivery app. It finds the relevant help articles, has Gemini answer from them, and shows its sources. If the articles don't cover a question, it is told to say so and suggest a human agent.

QuickBite is not a real company. Its 17 help articles in [`backend/quickbite/policies.md`](backend/quickbite/policies.md) were written for this demo, and the chatbot cannot see or change orders.

The search model was fine-tuned and measured on WixQA, a public dataset of real support questions, because QuickBite has no customer data of its own.

Developed by Sahil Singh and Umesh Menariya, K. J. Somaiya Institute of Management.

## Results on WixQA

Retrieval was measured on 200 expert-written questions from [WixQA](https://huggingface.co/datasets/Wix/WixQA), searching its 6,221 help-centre articles. Setups were compared on a separate set of 200 questions, and the best one there, fine-tuned dense search, is what the chatbot uses.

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

## Check on QuickBite

| 36 test questions | Result |
| :--- | ---: |
| Right article ranked first | 22 of 24 |
| Right article in the top 3 | 23 of 24 |
| Answerable questions refused by the filter | 0 of 24 |
| Uncovered questions caught by the filter | 1 of 12 |

This is a small sanity check, not a benchmark. The questions were written for this project alongside the articles, so they are easier than real ones. The filter catches very little, so refusing uncovered questions depends on Gemini.

## How it works

1. Each QuickBite article is one short passage. For WixQA, articles are split along their HTML headings into passages of up to 200 words.
2. The question is embedded and compared with every passage. Exact search takes about 14 ms even on the 33,627 WixQA passages, so there is no vector database.
3. The top three articles go to Gemini, which must answer from them and cite them by number.
4. The chatbot declines if the best match is very weak, if Gemini reports that the sources don't answer the question, or if the answer cites no valid source.

The site runs the fine-tuned model as a 34 MB 8-bit ONNX file, without PyTorch, to fit on a small server. The WixQA scores above are for the full-size model. The small version was only checked on the QuickBite questions.

### Fine-tuning

`BAAI/bge-small-en-v1.5` was trained for one epoch on 6,221 synthetic questions. Each came with a passage from the correct article and a BM25 hard negative: a passage from another article that shares its keywords. Training took 36 minutes on the CPU.

### Declining

The first plan was to decline whenever the retrieval score was low. To test it, I removed the correct articles and checked whether scores dropped. They barely did (AUROC 0.589, where 0.5 is chance), because related articles still score well. On the tuning set, the best cut-off would have refused 46% of answerable questions.

The score is now only a loose filter for off-topic questions. On WixQA it wrongly refuses 3.5% of the expert questions, and catches just 4.5% when the correct articles are missing. Harder cases depend on Gemini.

## Limitations

- Answer quality and Gemini's ability to decline have not been measured. `ml/sample_answers.py` saves the answers to the 36 QuickBite questions for checking by hand.
- Training questions were generated from the same articles used in the evaluation. No evaluation question appears in the training set, but results on a new set of articles could be lower.
- Some articles may answer a question without being labelled as correct, which would make the scores and the decline test look worse than they are.
- Each question is answered on its own, with no conversation memory.
- The search model is English only, so Hindi and Hinglish questions will work poorly.

## Run it

Needs Python 3.12 and Node.js. On macOS or Linux, use `source backend/venv/bin/activate` and `cp`.

```powershell
python -m venv backend\venv
backend\venv\Scripts\activate
pip install -r backend\requirements.txt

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

## Repeat the training and evaluation

```powershell
pip install -r ml\requirements.txt
python ml\prepare_data.py
mkdir artifacts
python ml\build_index.py BAAI/bge-small-en-v1.5 artifacts\base.npy
python ml\train_embedder.py
python ml\build_index.py artifacts\embedder artifacts\tuned.npy
python ml\evaluate.py dev
python ml\evaluate.py test
python ml\export_onnx.py
python ml\evaluate_quickbite.py
pytest backend\tests
```

## Data and licence

WixQA is released by Wix.com AI Research under the MIT License ([paper](https://arxiv.org/abs/2505.08643)). This code is also under the MIT License.
