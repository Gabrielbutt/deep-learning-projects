# Deep Learning Portfolio Projects

A compact portfolio repository containing two deep learning projects built from notebook-based experiments. The code is organized as reproducible notebooks plus Python script exports, with shared setup files for running the full collection.

## Projects

| Project | Description | Main techniques |
|---|---|---|
| Transformer Sequence Models and Text Generation | Builds sequence classifiers with embedding pooling, self-attention, multi-head attention, positional embeddings, and a small autoregressive character-level language model. | PyTorch, attention, transformer blocks, language modeling |
| Graph Convolutional Networks for Node and Graph Classification | Implements GCN layers from scratch and applies them to Cora node classification and PROTEINS graph classification. | PyTorch, PyTorch Geometric, sparse matrices, graph pooling |

## Repository structure

```text
.
├── notebooks/
│   ├── transformer_sequence_models.ipynb
│   └── graph_convolutional_networks.ipynb
├── src/
│   ├── transformer_sequence_models.py
│   └── graph_convolutional_networks.py
├── data/
│   └── README.md
├── results/
│   └── README.md
├── models/
├── requirements.txt
├── .gitignore
└── README.md
```

## Main features

- End-to-end sequence classification experiments with pooling and attention-based neural networks.
- Multi-head self-attention and transformer block implementation in PyTorch.
- Character-level autoregressive text generation with causal masking and temperature sampling.
- Manual Graph Convolutional Network implementation using sparse normalized adjacency matrices.
- Semi-supervised node classification on Cora.
- Graph-level classification on PROTEINS using batched block-diagonal adjacency matrices.

## Technologies used

Python, PyTorch, PyTorch Geometric, NumPy, SciPy, Matplotlib, tqdm, and Jupyter Notebook.

## Installation

Create and activate a virtual environment, then install the shared dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch Geometric installation can depend on the exact PyTorch and CUDA versions. If the generic install fails, use the official PyTorch Geometric installation selector to install matching wheels.

## How to run

Open the notebooks from the repository root:

```bash
jupyter notebook notebooks/
```

Or run the exported scripts:

```bash
python src/graph_convolutional_networks.py
python src/transformer_sequence_models.py
```

The notebook workflow is recommended because the projects include exploratory plots, intermediate checks, and long-running training cells.

## Dataset instructions

The GCN notebook downloads Cora and PROTEINS through PyTorch Geometric into the local `data/` folder.

The sequence modeling notebook expects dataset helper functions named `load_imdb`, `load_imdb_synth`, `load_xor`, and `load_toy`. If these came from a course-provided `dataset.py` file, place that file in the repository root before running the notebook. If the data cannot be redistributed, keep the loader file private and document where the data comes from.

## Results

- The Cora GCN experiment reached about **76% test accuracy** in the original run.
- The PROTEINS graph classifier reached about **84% validation accuracy** and **73% test accuracy** in the original run.
- The sequence experiments compare embedding pooling, self-attention, multi-head attention, positional embeddings, and a causal language model. Validation accuracy and generated text samples are printed directly by the notebook cells.

See `results/README.md` for a concise summary of expected outputs and where to store future plots or screenshots.

## What I learned

This project strengthened my understanding of how deep learning models handle structured data beyond standard tabular inputs. The sequence modeling work covers attention mechanisms and autoregressive generation, while the graph project shows how sparse adjacency matrices and message passing can be used for node-level and graph-level prediction.

## Future improvements

- Add reusable training utilities and configuration files.
- Save trained checkpoints under `models/`.
- Add confusion matrices and richer evaluation plots.
- Replace the manual graph batching implementation with PyTorch Geometric data loaders for better scalability.
- Add a small demo script for sampling generated text from a saved language model.
