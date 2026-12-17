# MEMIT Experimental Results

## Experimental Overview

This experiment reproduced a small-scale demonstration
of Mass-Editing Memory in a Transformer (MEMIT) using
the original authors' implementation and GPT-2 XL.

Two factual associations were simultaneously modified
using targeted updates to transformer feedforward layers.

## Computational Environment

| Component | Value |
|---|---|
| Computing Platform | Unity HPC |
| Model | GPT-2 XL |
| Parameters | 1,557,611,200 |
| GPU | NVIDIA A16 |
| Editing Runtime | 52.10 seconds |
| Peak GPU Memory | 7.32 GB |
| Modified Layers | 13, 14, 15, 16, 17 |
| Simultaneous Edits | 2 |

## Efficacy

| Subject | Before | After |
|---|---|---|
| LeBron James | Basketball | Football |
| Michael Jordan | Basketball | Baseball |

Both requested factual edits successfully changed
the model's highest-probability next-token prediction.

## Target Token Probabilities

| Subject | Before | After |
|---|---:|---:|
| LeBron James | 0.3775% | 95.9469% |
| Michael Jordan | 1.3485% | 96.5049% |

## Evaluation Summary

| Metric | Successful | Percentage |
|---|---:|---:|
| Efficacy | 2/2 | 100% |
| Generalization | 0/2 | 0% |
| Specificity | 3/4 | 75% |

## Discussion

Both requested factual associations were successfully
modified. However, the requested answers did not become
the highest-probability predictions when alternative
prompt structures were introduced.

The probability assigned to both requested answers
increased under alternative phrasing, indicating that
the edits influenced predictions beyond the original
editing prompts.

Three of the four control prompts retained their
original highest-probability prediction.

The Lionel Messi prediction changed from soccer to
football. Although this counted as a specificity
failure under the exact-match evaluation, both terms
can describe the same sport.

## Limitations

This experiment used two simultaneous edits and eight
evaluation prompts. The evaluation metrics were
simplified for a small-scale reproduction.

The results should not be interpreted as estimates
of MEMIT's overall performance or as a reproduction
of the complete benchmark evaluation.

## Reproduction

Run the following command from the repository root
with the configured environment activated.

    python -u memit_reproduction.py

## Experimental Data

The complete numerical results are available in
reproduction_results/memit_results.csv.
