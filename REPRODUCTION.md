# CSC 492: Large Language Models Final Project

## Mass-Editing Memory in a Transformer (MEMIT)

**Student:** Matthew Moretta  
**University:** University of Rhode Island  
**Course:** CSC 492 – Large Language Models  
**Original Publication:** ICLR 2023

## 1. Research Paper

Meng, K., Sharma, A. S., Andonian, A.,
Belinkov, Y., & Bau, D. (2023).
Mass-Editing Memory in a Transformer.

Paper: https://arxiv.org/abs/2210.07229

Original Repository: https://github.com/kmeng01/memit

## 2. Project Objective

The objective of this project is to reproduce a small-scale
demonstration of the MEMIT algorithm using a pretrained
GPT-2 XL language model.

The experiment investigates whether multiple factual
associations can be simultaneously modified through
targeted updates to transformer feedforward weight matrices.

## 3. Experimental Design

Two factual associations will be modified simultaneously.

| Subject | Original Association | Requested Association |
|---------|----------------------|-----------------------|
| LeBron James | Basketball | Football |
| Michael Jordan | Basketball | Baseball |

The model's predictions will be recorded before and after
the MEMIT algorithm is applied.

## 4. Evaluation Criteria

- Efficacy: Whether the requested factual edits succeed.
- Generalization: Whether edited knowledge transfers to
  differently worded prompts.
- Specificity: Whether unrelated factual predictions
  remain intact.

## 5. Computing Environment

The experiment uses the Unity High Performance Computing
cluster.

| Component | Configuration |
|-----------|---------------|
| GPU | NVIDIA A16 |
| GPU Memory | 15 GB |
| Python | 3.9.7 |
| PyTorch | 1.12.1 |
| Transformers | 4.23.1 |
| NumPy | 1.25.2 |
| PyArrow | 17.0.0 |
| Datasets | 1.18.3 |
| SciPy | 1.9.2 |

## 6. Dependency Compatibility Challenges

### Intel MKL

The original environment configuration installed a newer
version of Intel MKL that was incompatible with PyTorch
1.12.1. This produced an undefined iJIT_NotifyEvent
symbol error.

The issue was resolved by installing MKL 2024.0.

### PyArrow

The original Hugging Face Datasets implementation depended
on PyExtensionType, which was removed from PyArrow 21.0.0.

The issue was resolved by installing PyArrow 17.0.0.

### NumPy

NumPy 1.26.4 conflicted with the original SciPy 1.9.2
dependency. Compatibility was restored by installing
NumPy 1.25.2.

## 7. Implementation

I used the original MEMIT implementation to simultaneously
modify two factual associations within GPT-2 XL. The
algorithm updated the feedforward weight matrices in
transformer layers 13 through 17.

I created memit_reproduction.py to record and compare
next-token predictions and probabilities before and after
applying MEMIT.

## 8. Experimental Results

The experiment achieved the following results:

- Efficacy: 100% (2/2)
- Generalization: 0% (0/2)
- Specificity: 75% (3/4)

The editing procedure required 52.10 seconds and consumed
7.32 GB of peak GPU memory.

Complete results are available in
[EXPERIMENT_RESULTS.md] (EXPERIMENT_RESULTS.md).
## 9. Acknowledgments

This project builds upon the original MEMIT implementation
developed by Meng et al. The original repository and
license are preserved.
