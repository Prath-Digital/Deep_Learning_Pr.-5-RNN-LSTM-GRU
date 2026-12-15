# Deep Learning PR 5 — Sentiment Analysis with RNN, LSTM & GRU

## Empirical Sequence Modelling, BPTT Gradient Flow & Gated Cell Benchmarking on 50K IMDB Reviews

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)](https://www.tensorflow.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3.15-red.svg)](https://keras.io/)
[![Dataset: IMDB 50K](<https://img.shields.io/badge/Dataset-IMDB%20(50K%20Reviews)-teal.svg>)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
[![Best Model: GRU 89.21%](https://img.shields.io/badge/Best%20Model-GRU%20(89.21%25%20Acc%20%7C%200.9545%20AUC)-brightgreen.svg)]()
[![Status: Complete](https://img.shields.io/badge/Status-100%25%20Complete-brightgreen.svg)]()

---

## 📌 Executive Overview & Project Scope

Natural language sentiment depends on **word order**, **negation scope** (`"not good"` vs. `"good, not bad"`), and **long-range context** across multi-paragraph reviews. While an order-blind feed-forward ANN treats every word position as an independent input slot (`1,241,729` parameters for `MAXLEN=450`), recurrent neural networks share weights across time and maintain an evolving hidden state.

This repository delivers all **seven tasks (Tasks 1–7)** of **Deep Learning Practical Report 5 (PR 5)** inside a single reproducible notebook ([`DL_PR5.ipynb`](DL_PR5.ipynb)) and standalone HTML export ([`DL_PR5.html`](DL_PR5.html)), accompanied by `21` high-resolution diagnostic figures + benchmark CSV in [`plots/`](plots/) and pinned dependencies in [`requirements.txt`](requirements.txt). All experiments are restricted to `Dense`, `SimpleRNN`, `LSTM`, and `GRU` architectures trained from scratch (no Bidirectional layers, Attention, Transformers, or pretrained embeddings).

### Core Topics & Tasks Implemented:

1. **Task 1 — Text Loading, Cleaning, Tokenisation & Padding:** Removed `418` exact duplicate reviews before splitting (`50,000 → 49,582`) to prevent data leakage, stripped HTML tags and non-letter noise while retaining apostrophes and negation stop-words, analysed word-count percentiles (`mean=230.0`, `median=172.0`, `90th=449.0`), fit `Tokenizer(num_words=10000, oov_token='<OOV>')` strictly on the `80%` training split (`39,665` reviews), and applied `padding='pre'` at `MAXLEN=450`.
2. **Task 2 — RNN Intuition, Order-Blind ANN Baseline & Forward Pass:** Trained the `Embedding → Flatten → Dense(64) → Dense(1)` baseline (`87.13%` accuracy, `1,241,729` params), derived $h(t) = \tanh(W_{xh}x(t) + W_{hh}h(t-1) + b)$, implemented a 4-step NumPy forward pass with heatmap visualisation, verified exact equivalence against Keras `SimpleRNN` (`np.allclose = True`, max diff `7.98e-08`), and confirmed `64 × (32 + 64 + 1) = 6,208` recurrent weights.
3. **Task 3 — Four RNN Topologies & `SimpleRNN(64)` Sentiment Model:** Demonstrated One-to-One, One-to-Many, Many-to-One, and Many-to-Many tensor shapes, trained `SimpleRNN(64)` with `EarlyStopping(patience=3)` (`82.55%` accuracy, `0.8930` ROC-AUC), and inspected learned `Embedding(10000, 32)` vectors (`cos('good', 'great') = 0.7003`, `cos('good', 'bad') = -0.7597`).
4. **Task 4 — BPTT, Vanishing/Exploding Gradients & Clipping:** Derived the product-of-Jacobians BPTT chain, measured per-time-step `tf.GradientTape` norms across `450` steps, ran the `[50, 100, 200, 300]` padding-length experiment, and demonstrated `SGD(lr=2.0)` exploding loss (`~16.1–16.4`) tamed by `clipnorm=1.0` (`~1.7–3.0`).
5. **Task 5 — Long Short-Term Memory (`LSTM`):** Formalised forget/input/candidate/output gates and the additive cell-state highway, verified `4 × 64 × (32 + 64 + 1) = 24,832` params, traced a 4-step NumPy LSTM table, trained `LSTM(64)` (`88.80%` accuracy, `0.9514` ROC-AUC) and `Stacked LSTM(64→32)` (`87.50%` accuracy), and compared gradient flow against `SimpleRNN`.
6. **Task 6 — Gated Recurrent Unit (`GRU`):** Derived update/reset gates, verified Keras `reset_after=True` formula `3 × (2048 + 4096 + 128) = 18,816` params, trained `GRU(64)` (`89.21%` accuracy, `0.9545` ROC-AUC), plotted 3-way `SimpleRNN` vs. `LSTM` vs. `GRU` gradient norms, and ran a `32 / 64 / 128` hidden-unit sensitivity study.
7. **Task 7 — 5-Model Benchmark, Length Robustness, Error Analysis & Inference:** Built the highlighted benchmark table, combined ROC curves, Short/Medium/Long accuracy comparison, 8-review error analysis (`4 FP` + `4 FN`), reusable `predict_sentiment(text)` tested on 7 edge-case sentences, and final production recommendation.

---

## 📊 Dataset Reference, Citation & Preprocessing Summary

| Attribute | Specification |
| :--- | :--- |
| **Dataset** | **IMDB Dataset of 50K Movie Reviews** ([Kaggle Link](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)) |
| **Original Citation** | Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, & Christopher Potts (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics (ACL-HLT 2011), pp. 142–150, Stanford AI Lab. |
| **Raw Size & Balance** | `50,000` rows × `2` columns (`review`, `sentiment`: `25,000` positive / `25,000` negative, `0` nulls) |
| **Deduplication** | Removed `418` exact duplicate rows **before splitting** → `49,582` unique reviews (`24,884` pos / `24,698` neg) |
| **Train / Test Split** | `80 / 20` stratified (`random_state=42`): `39,665` train / `9,917` test |
| **Text Cleaning** | Lowercased, stripped `<br />` HTML tags via `re.sub(r'<.*?>', ' ', s)`, kept letters + apostrophes (`don't`, `can't`), preserved negation stop-words (`not`, `no`, `never`) |
| **Tokenisation & Padding** | `Tokenizer(num_words=10000, oov_token='<OOV>')` fit on train only (`108,132` unique training words); `pad_sequences(..., maxlen=450, padding='pre', truncating='pre')` |

---

## 🔬 Core Architectures & Design Rationale

### 1. Order-Blind ANN Baseline (`1,241,729` Params | `87.13%` Acc)

Flattening `450` token embeddings (`450 × 32 = 14,400` dims) into `Dense(64, relu)` creates `921,664` dense weights alone—treating each word index position as an independent feature slot with zero weight sharing across time. While high-frequency sentiment words still yield `87.13%` accuracy (`0.9433` ROC-AUC), parameter count scales linearly with `MAXLEN`.

### 2. SimpleRNN (`326,273` Total / `6,208` Recurrent Params | `82.55%` Acc)

`SimpleRNN(units=64)` applies the shared recurrence $h(t) = \tanh(W_{xh}x(t) + W_{hh}h(t-1) + b)$ across all `450` steps with a fixed `6,208` recurrent weights (`64 × (32 + 64 + 1)`), completely independent of `MAXLEN`. However, backpropagating through `450` un-gated `tanh` Jacobians causes early-step gradients to decay down to `~6e-04` across `t = 10..200`, starving early review context and dragging test accuracy down to **`82.55%`** (`80.17%` on long reviews `>250` words).

### 3. Long Short-Term Memory — `LSTM` (`344,897` Total / `24,832` Recurrent Params | `88.80%` Acc)

`LSTM(64)` introduces a dedicated cell state $C(t) = f(t) \odot C(t-1) + i(t) \odot g(t)$ governed by forget, input, and output gates (`4 × 64 × (32 + 64 + 1) = 24,832` recurrent params). Because $C(t)$ updates additively when $f(t) \approx 1$, gradients reach early time steps smoothly (`~24%` relative `||dL/dC||` retention at `t=1`), boosting test accuracy by **`+6.25%`** over `SimpleRNN` to **`88.80%`** (`0.9514` ROC-AUC, `0.9064` Recall). Stacking a second layer (`Stacked LSTM(64→32)`, `357,281` params) slows epochs to `60.58s` and overfits slightly (`87.50%`).

### 4. Gated Recurrent Unit — `GRU` (`338,881` Total / `18,816` Recurrent Params | `89.21%` Acc)

`GRU(64)` merges LSTM's forget and input gates into a single update gate $z(t)$ alongside a reset gate $r(t)$ and eliminates the separate cell state (`3 × (64×32 + 64² + 2×64) = 18,816` recurrent params under Keras `reset_after=True`—`24.2%` fewer recurrent weights than `LSTM(64)`). Removing the extra output-gate $\tanh$ bottleneck enables strong sustained hidden-state gradient flow (`7.31e-04` at `t=1`) and yields the **#1 overall model** at **`89.21%`** accuracy, **`0.8925`** F1, and **`0.9545`** ROC-AUC.

---

## 📈 Key Visualizations & Diagnostic Findings

### Task 1 & Task 2: Length Distribution & Manual NumPy RNN Forward Pass

| Cleaned Review Word Counts (`Mean=230.0`, `Median=172.0`, `95th=587.0`) | Manual 4-Step NumPy RNN Hidden States (`np.allclose` vs. Keras: `7.98e-08`) |
| :---: | :---: |
| ![Review Length Distribution](plots/length_distribution.png) | ![Manual RNN Forward Pass Heatmap](plots/rnn_forward_heatmap.png) |
| _Figure 1: Right-skewed IMDB lengths justifying `MAXLEN = 450` (~90th pct)._ | _Figure 2: Hidden state $h(t) \in [-1, 1]$ verified identically against Keras `SimpleRNN`._ |

---

### Task 4 & Task 6: BPTT Gradient Flow & Exploding Gradient Clipping

| 3-Way `GradientTape` Norm Across 450 Steps (`SimpleRNN` vs. `LSTM` vs. `GRU`) | Exploding Gradient (`SGD lr=2.0`) vs. Gradient Clipping (`clipnorm=1.0`) |
| :---: | :---: |
| ![Gradient Norms All Cells](plots/gradient_norms_all_cells.png) | ![Exploding Gradient Clipping](plots/exploding_gradient_clipping.png) |
| _Figure 3: `GRU` (`7.31e-04` at `t=1`) and `LSTM` cell state (`24%` retention) preserve early-step gradients smoothly while `SimpleRNN` decays ~16× across the sequence interior._ | _Figure 4: `clipnorm=1.0` suppresses exploding loss spikes (`~16.1–16.4 → ~1.7–3.0`), though it does not cure vanishing gradients._ |

---

### Task 3, Task 5 & Task 6: Learning Curves & Hidden-Unit Sensitivity

| Combined Training & Validation Curves (`SimpleRNN` vs. `LSTM` vs. `GRU`) | Hidden-Unit Sensitivity Study (`32`, `64`, `128` Units, 6 Epochs) |
| :---: | :---: |
| ![Training Curves RNN LSTM GRU](plots/training_curves_rnn_lstm_gru.png) | ![Hidden Unit Sensitivity](plots/hidden_unit_sensitivity.png) |
| _Figure 5: Gated `LSTM` and `GRU` converge smoothly by Epochs 2–3 while `SimpleRNN` oscillates._ | _Figure 6: `32–64` units hit the accuracy sweet spot; `128` units quadruple recurrent weights and overfit._ |

---

### Task 7: ROC Curves & Sequence-Length Robustness

| Combined ROC Curves (`ANN Baseline`, `SimpleRNN`, `LSTM`, `GRU`) | Test Accuracy by Review Length (`SimpleRNN` vs. Best Model `GRU`) |
| :---: | :---: |
| ![Combined ROC Curves](plots/roc_curves.png) | ![Accuracy by Review Length](plots/accuracy_by_length.png) |
| _Figure 7: `GRU` (`0.9545`) and `LSTM` (`0.9514`) dominate across all decision thresholds._ | _Figure 8: `SimpleRNN` drops `-4.84%` on `Long (>250)` reviews vs. only `-0.82%` for `GRU`._ |

---

## 🏆 Full 5-Model Quantitative Results Matrix

| Model | Total Parameters | Time / Epoch (s) | Epochs Trained | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANN Baseline** | `1,241,729` | `2.08` | `5` | `0.8713` | `0.8754` | `0.8670` | `0.8712` | `0.9433` |
| **SimpleRNN** | `326,273` | `10.12` | `7` | `0.8255` | `0.8411` | `0.8041` | `0.8222` | `0.8930` |
| **LSTM** | `344,897` | `37.35` | `5` | `0.8880` | `0.8749` | **`0.9064`** | `0.8904` | `0.9514` |
| **Stacked LSTM** | `357,281` | `60.58` | `8` | `0.8750` | `0.8882` | `0.8590` | `0.8733` | `0.9454` |
| **GRU (Winner)** | `338,881` | `41.77` | `6` | **`0.8921`** | **`0.8927`** | `0.8923` | **`0.8925`** | **`0.9545`** |

![5-Model Benchmark Table](plots/results_table.png)

---

## 💡 Recommendation & Key Technical Takeaways

- **Which Recurrent Cell Should We Use?** Deploy **`GRU(64)`** for production movie-review sentiment classification. It ranked **#1** in Test Accuracy (`89.21%`), Precision (`0.8927`), F1 (`0.8925`), and ROC-AUC (`0.9545`), maintained `88.63%` accuracy on long reviews (`>250` words), and required **`24.2%` fewer recurrent parameters** than `LSTM(64)` (`18,816` vs. `24,832`) while avoiding the `60.58s/epoch` overhead and overfitting of `Stacked LSTM`.
- **Error & Custom Inference Insights:** On `9,917` test reviews, `GRU(64)` logged `534` false positives and `536` false negatives—commonly triggered by back-loaded plot reversals or positive praise of an actor/score inside a negative review. On `predict_sentiment()`, it nailed long positive (`0.9993`), long negative (`0.0026`), sarcastic (`0.0194`), and mixed contrast (`0.2069`) inputs, while struggling on 1–6 word out-of-distribution phrases (`"boring"`, `"this film is not good"`) preceded by `444+` pre-padded zeros.
- **Two Architectural Limitations:** (1) Training `Embedding(10000, 32)` from scratch lacks pretrained lexical/world knowledge; (2) single-direction left-to-right reading compresses an entire review into one terminal vector $h_T$.
- **Tools & Libraries Used:** `Python 3.12`, `TensorFlow 2.21.0`, `Keras 3.15.1`, `NumPy`, `Pandas`, `Scikit-Learn`, `Matplotlib`, `Seaborn`, and `Jupyter / nbconvert`.

---

## 🎥 Video

- **Walkthrough Video (Face PiP + Screen):**
  <video src="DL_PR5_Prath_Udhnawala_11120.mp4" controls width="640" height="360">Your environment doesn't support this video</video>
  *(Placeholder `DL_PR5_Prath_Udhnawala_11120.mp4` staged — replace with the final 5–10 min recorded MP4/MOV walkthrough or paste the unlisted YouTube / Google Drive link here.)*

---

## 📁 Repository Structure

```text
Deep_Learning_Pr.-5-RNN-LSTM-GRU/
├── DL_PR5.ipynb                              # Executed master notebook (Tasks 1–7, 0 errors)
├── DL_PR5.html                               # Exported standalone HTML report
├── DL_PR5_Prath_Udhnawala_11120.mp4          # Video walkthrough placeholder (Face PiP + Screen)
├── requirements.txt                          # Pinned Python package dependencies
├── .gitignore                                # Ignores large CSV, caches & assessment doc
├── README.md                                 # Project documentation & visual benchmark report
└── plots/
    ├── length_distribution.png               # Task 1.4: Word-count histogram & sentiment boxplot
    ├── ann_baseline_curves.png               # Task 2.1: Order-blind ANN baseline loss/accuracy
    ├── rnn_forward_heatmap.png               # Task 2.3: Manual 4-step NumPy RNN hidden states
    ├── simplernn_training_curves.png         # Task 3.4: SimpleRNN training & validation curves
    ├── simplernn_confusion_matrix.png        # Task 3.5: SimpleRNN test confusion matrix
    ├── gradient_norm_simplernn.png           # Task 4.3: SimpleRNN GradientTape norm (log scale)
    ├── accuracy_vs_seq_length.png            # Task 4.4: SimpleRNN accuracy at lengths 50–300
    ├── exploding_gradient_clipping.png       # Task 4.5: SGD lr=2.0 unclipped vs. clipnorm=1.0
    ├── lstm_training_curves.png              # Task 5.5: LSTM training & validation curves
    ├── lstm_confusion_matrix.png             # Task 5.5: LSTM test confusion matrix
    ├── gradient_norm_lstm_vs_rnn.png         # Task 5.6: LSTM vs. SimpleRNN gradient flow
    ├── stacked_lstm_training_curves.png      # Task 5.7: Stacked LSTM training curves
    ├── stacked_lstm_confusion_matrix.png     # Task 5.7: Stacked LSTM test confusion matrix
    ├── gru_training_curves.png               # Task 6.4: GRU training & validation curves
    ├── gru_confusion_matrix.png              # Task 6.4: GRU test confusion matrix
    ├── training_curves_rnn_lstm_gru.png      # Task 6.4: Combined 3-cell learning curves
    ├── gradient_norms_all_cells.png          # Task 6.5: 3-way SimpleRNN vs. LSTM vs. GRU gradients
    ├── hidden_unit_sensitivity.png           # Task 6.6: Accuracy & params across 32/64/128 units
    ├── results_table.png                     # Task 7.1: Rendered 5-model benchmark image
    ├── results_table.csv                     # Task 7.1: Exported 5-model benchmark CSV
    ├── roc_curves.png                        # Task 7.2: Combined ROC curves with AUC legend
    └── accuracy_by_length.png                # Task 7.3: Short / Medium / Long grouped bar chart
```

---

## 💻 Installation & Reproduction Guide

### Prerequisites

- Python `3.10+` (tested on Python `3.12`)
- `IMDB Dataset.csv` downloaded from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and placed in the repository root

### Step 1: Clone the Repository

```bash
git clone https://github.com/Prath-Digital/Deep_Learning_Pr.-5-RNN-LSTM-GRU.git
cd Deep_Learning_Pr.-5-RNN-LSTM-GRU
```

### Step 2: Create Virtual Environment & Install Dependencies

```bash
# Windows (PowerShell)
python -m venv dl_env
.\dl_env\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3: Execute the Complete Notebook & Export HTML

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --inplace DL_PR5.ipynb
jupyter nbconvert --to html DL_PR5.ipynb
```

---

## ✅ Submission Checklist

- [x] **Task 1 (Data Pipeline):** `IMDB Dataset.csv` loaded, `418` duplicates removed before splitting, HTML/punctuation cleaned while keeping apostrophes & negation words, length histogram + boxplot saved, `Tokenizer(10000, <OOV>)` fit on train only, `padding='pre'` at `MAXLEN=450`.
- [x] **Task 2 (ANN & RNN Foundations):** Order-blind ANN baseline (`87.13%`), RNN equations, 4-step NumPy forward pass heatmap, `np.allclose` Keras check (`7.98e-08`), `6,208` param formula verified, ANN vs. RNN table.
- [x] **Task 3 (Types & SimpleRNN):** All 4 RNN topologies verified on dummy tensors, `SimpleRNN(64)` trained & evaluated (`82.55%`, `0.8930` AUC), embedding vectors & cosine similarities printed.
- [x] **Task 4 (BPTT & Gradient Problems):** BPTT derivation, `GradientTape` per-step norms, sequence-length study (`50, 100, 200, 300`), exploding gradient demo with & without `clipnorm=1.0`, problems summary table.
- [x] **Task 5 (LSTM):** Theory & equations, `24,832` param verification, 4-step NumPy LSTM gate trace, `LSTM(64)` (`88.80%`), LSTM vs. SimpleRNN gradient comparison, `Stacked LSTM` (`87.50%`).
- [x] **Task 6 (GRU):** Theory & `GRU vs. LSTM` table, `18,816` `reset_after=True` param verification, `GRU(64)` (`89.21%`), 3-way gradient comparison, `32/64/128` sensitivity study.
- [x] **Task 7 (Comparison & Inference):** Highlighted 5-model table, combined ROC curves, length-bucket grouped bar chart, 8 misclassified reviews analysed, `predict_sentiment()` tested on 7 custom sentences, final recommendation written.
- [x] **Deliverables & Repo:** `DL_PR5.ipynb`, `DL_PR5.html`, `plots/`, `requirements.txt`, `README.md`, and video placeholder `DL_PR5_Prath_Udhnawala_11120.mp4` ready; replace placeholder with final recording before pushing video.
