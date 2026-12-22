# algorithm-system-cv-ml-interview-prep

A comprehensive, **Jupyter-notebook-based learning repository** for preparing technical
interviews across Algorithm, System, Computer Vision, Machine Learning, Applied ML,
Data Science, and LLM/RAG roles.

Every notebook is designed to be **runnable**, **visual**, and **interview-ready**:
theory + intuition, from-scratch implementations, library implementations, complexity
analysis, metrics, failure modes, and a "explain it in 2 minutes" cheat sheet.

> **Portfolio note:** This repository is a personal *learning and interview-preparation*
> project. The goal is clarity and breadth of understanding, not production code.

---

## Purpose

Turn a broad interview roadmap into practical, hands-on notebooks that let you:

- **Learn** each topic from intuition to implementation.
- **Run** real Python code on a normal laptop (synthetic data where possible).
- **Visualize** the key ideas (plots, decision boundaries, attention maps, paths).
- **Practice** with interview questions + strong model answers.
- **Explain** any topic clearly in ~2 minutes during an interview.

## Target roles

- Algorithm Engineer
- System Engineer
- Computer Vision Engineer
- Machine Learning Engineer / Applied ML Engineer
- Data Scientist
- LLM / RAG Engineer

---

## Repository structure

| Folder | Topic area |
| --- | --- |
| `00_python_numpy_pandas/` | Python, NumPy, pandas, Matplotlib, SQL concepts |
| `01_big_o_data_structures/` | Big-O, data structures, sorting, classic problems |
| `02_graphs_path_planning/` | BFS/DFS, Dijkstra, Bellman-Ford, A*, RRT |
| `03_math_probability_statistics/` | Linear algebra, probability, PCA/SVD, optimization, numerical stability, A/B testing, causal & conformal prediction |
| `04_classical_ml_metrics/` | Classical ML pipeline, models, losses, optimizers, metrics, imbalance, feature engineering, recommenders |
| `05_pytorch_dataloader_training_loop/` | Datasets, DataLoaders, training/validation loops, reproducibility |
| `06_deep_learning_core/` | MLP, CNN, RNN/LSTM, Transformers, autoencoders, GAN/GNN |
| `docs/` | Source roadmap documents |

Each folder contains one or more notebooks following the **standard 12-section template**:

1. Title and learning objectives
2. Intuition: what problem does this solve?
3. Theory explanation
4. Minimal implementation from scratch (when relevant)
5. Library-based implementation (when relevant)
6. Visualization / plots
7. Complexity analysis: time and space
8. Metrics and evaluation
9. Failure modes and edge cases
10. Mini exercise
11. Summary cheat sheet ("explain in 2 minutes")

---

## Installation

**Requires Python 3.10+.**

### Option A — pip + virtualenv

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Option B — conda

```bash
conda env create -f environment.yml
conda activate probe
```

## Running the notebooks

```bash
jupyter lab    # or: jupyter notebook
```

Then open any `.ipynb` and run cells top-to-bottom. Notebooks are self-contained.

## License

Copyright (c) 2026 Ruslan. All rights reserved. Shared for viewing as a portfolio project. See individual library licenses for any pretrained models used.

Some diagrams come from third parties and belong to their owners, including Wikipedia (SVD) and Christopher Olah's blog, colah.github.io (LSTM/GRU).
