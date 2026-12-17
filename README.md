# CSC 492 — Large Language Models Final Project

## Reproduction of Mass-Editing Memory in a Transformer (MEMIT)

**Student:** Matthew Moretta  
**University:** University of Rhode Island  
**Course:** CSC 492 — Large Language Models  
**Semester:** Fall 2026  
**Original Publication:** ICLR 2023

## Project Overview

This project reproduces a small-scale factual knowledge
editing experiment using the MEMIT algorithm and a
pretrained GPT-2 XL language model.

The experiment investigates whether multiple factual
associations can be modified simultaneously through targeted
updates to transformer feedforward weight matrices.

## Project Contributions

| File | Description |
|---|---|
| [Experimental implementation](memit_reproduction.py) | Commented Python reproduction |
| [Reproduction documentation](REPRODUCTION.md) | Methodology and environment configuration |
| [Experimental results](EXPERIMENT_RESULTS.md) | Results and interpretation |
| [Raw results](reproduction_results/memit_results.csv) | Recorded prediction probabilities |
| [MEMIT algorithm](memit/memit_main.py) | Annotated weight update procedure |
| [Key computation](memit/compute_ks.py) | Annotated key representation extraction |
| [Target computation](memit/compute_z.py) | Annotated target representation optimization |

## Experimental Results

| Evaluation Metric | Result |
|---|---:|
| Efficacy | 100% (2/2) |
| Generalization | 0% (0/2) |
| Specificity | 75% (3/4) |

| Subject | Original Prediction | Edited Prediction |
|---|---|---|
| LeBron James | Basketball | Football |
| Michael Jordan | Basketball | Baseball |

## Computational Resources

- University of Rhode Island Unity HPC
- NVIDIA A16 GPU
- GPT-2 XL (1.56 billion parameters)
- Editing runtime of 52.10 seconds
- Peak GPU memory consumption of 7.32 GB
- Transformer layers 13–17 modified

## How to Run

After configuring the environment and caching GPT-2 XL,
execute the following command from the repository root.

```bash
python -u memit_reproduction.py
```

## Scope and Limitations

This project reproduces a subset of the original research
methodology using two simultaneous factual edits and eight
evaluation prompts. The reported metrics use simplified
next-token evaluation criteria.

## Acknowledgments

This repository is a fork of the original MEMIT implementation
developed by Meng et al. The original algorithm and license
have been preserved.

- [Original Research Paper](https://arxiv.org/abs/2210.07229)
- [Original GitHub Repository](https://github.com/kmeng01/memit)

---

# Original Repository Documentation

# MEMIT: Mass-Editing Memory in a Transformer

Editing thousands of facts into a transformer memory at once.

<!-- [![Colab MEMIT Demo](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kmeng01/memit/blob/main/notebooks/memit.ipynb) -->

## Table of Contents

- [Installation](#installation)
- [MEMIT Algorithm Demo](#memit-algorithm-demo)
- [Running the Full Evaluation Suite](#running-the-full-evaluation-suite)
- [Generating Scaling Curves](#generating-scaling-curves)
- [How to Cite](#how-to-cite)

## Installation

We recommend `conda` for managing Python, CUDA, and PyTorch; `pip` is for everything else. To get started, simply install `conda` and run:
```bash
CONDA_HOME=$CONDA_HOME ./scripts/setup_conda.sh
```

`$CONDA_HOME` should be the path to your `conda` installation, e.g., `~/miniconda3`.

## MEMIT Algorithm Demo

[`notebooks/memit.ipynb`](notebooks/memit.ipynb) demonstrates MEMIT. The API is simple; simply specify a *requested rewrite* of the following form:

```python
request = [
    {
        "prompt": "{} plays the sport of",
        "subject": "LeBron James",
        "target_new": {
            "str": "football"
        }
    },
    {
        "prompt": "{} plays the sport of",
        "subject": "Michael Jordan",
        "target_new": {
            "str": "baseball"
        }
    },
]
```

Other similar example(s) are included in the notebook.

## Running the Full Evaluation Suite

[`experiments/evaluate.py`](experiments/evaluate.py) can be used to evaluate any method in [`baselines/`](baselines/).

For example:
```
python3 -m experiments.evaluate \
    --alg_name=MEMIT \
    --model_name=EleutherAI/gpt-j-6B \
    --hparams_fname=EleutherAI_gpt-j-6B.json \
    --num_edits=10000 \
    --use_cache
```
Results from each run are stored at `results/<method_name>/run_<run_id>` in a specific format:
```bash
results/
|__ MEMIT/
    |__ run_<run_id>/
        |__ params.json
        |__ case_0.json
        |__ case_1.json
        |__ ...
        |__ case_10000.json
```

To summarize the results, you can use [`experiments/summarize.py`](experiments/summarize.py):
```bash
python3 -m experiments.summarize --dir_name=MEMIT --runs=run_<run1>,run_<run2>
```

Running `python3 -m experiments.evaluate -h` or `python3 -m experiments.summarize -h` provides details about command-line flags.

## How to Cite

```bibtex
@article{meng2022memit,
  title={Mass Editing Memory in a Transformer},
  author={Kevin Meng and Sen Sharma, Arnab and Alex Andonian and Yonatan Belinkov and David Bau},
  journal={arXiv preprint arXiv:2210.07229},
  year={2022}
}
```
