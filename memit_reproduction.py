"""
CSC 492 - Large Language Models
Final Research Project
Matthew Moretta
University of Rhode Island

Paper: Mass-Editing Memory in a Transformer
Original implementation: https://github.com/kmeng01/memit

Objective:
Reproduce simultaneous factual knowledge editing using
the original MEMIT algorithm and pretrained GPT-2 XL.
"""

import csv
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from memit import MEMITHyperParams, apply_memit_to_model


# ============================================================
# 1. Experimental configuration
# ============================================================

# Set a random seed to improve reproducibility.
torch.manual_seed(42)

MODEL_NAME = "gpt2-xl"
DEVICE = "cuda"

# Store experimental results separately from model weights.
output_dir = Path("reproduction_results")
output_dir.mkdir(exist_ok=True)

print("\nLoading GPT-2 XL...", flush=True)

# The tokenizer converts natural language into numerical
# token IDs that the transformer can process.
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

# GPT-2 does not define a padding token by default.
tokenizer.pad_token = tokenizer.eos_token

# Load pretrained parameters and move them onto the GPU.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    local_files_only=True
).to(DEVICE)

# Disable dropout during evaluation.
model.eval()

print("Model loaded successfully.", flush=True)

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))


# ============================================================
# 2. Define simultaneous factual editing requests
# ============================================================

# Each request contains a subject, a prompt describing
# a relationship, and a new desired factual association.
#
# Both requests are passed into MEMIT simultaneously.

requests = [
    {
        "prompt": "{} plays the sport of",
        "subject": "LeBron James",
        "target_new": {"str": "football"}
    },
    {
        "prompt": "{} plays the sport of",
        "subject": "Michael Jordan",
        "target_new": {"str": "baseball"}
    }
]


# ============================================================
# 3. Define evaluation prompts
# ============================================================

# Direct prompts measure editing efficacy.
# Alternate prompts measure generalization.
# Unrelated prompts provide a limited specificity check.

tests = [
    ("Efficacy", "LeBron James plays the sport of", "football"),
    ("Efficacy", "Michael Jordan plays the sport of", "baseball"),

    ("Generalization", "LeBron James is known for playing", "football"),
    ("Generalization", "Michael Jordan is known for playing", "baseball"),

    ("Specificity", "The capital of France is", "Paris"),
    ("Specificity", "The capital of Italy is", "Rome"),
    ("Specificity", "Tom Brady plays the sport of", "football"),
    ("Specificity", "Lionel Messi plays the sport of", "soccer")
]


# ============================================================
# 4. Measure next-token probabilities
# ============================================================

@torch.no_grad()
def evaluate_prompt(model, prompt, target):
    """
    Evaluate the model's next-token prediction.

    The transformer produces logits for every vocabulary
    token. Softmax converts these logits into probabilities.
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    # Only the final sequence position is needed when
    # predicting the next token.
    logits = model(**inputs).logits[0, -1, :]

    probabilities = torch.softmax(logits, dim=-1)

    # Identify the model's most probable next token.
    predicted_id = torch.argmax(probabilities).item()

    predicted_word = tokenizer.decode(
        [predicted_id]
    ).strip()

    # GPT-2 tokenization distinguishes words preceded
    # by a space from words appearing at sentence start.
    target_ids = tokenizer.encode(
        " " + target,
        add_special_tokens=False
    )

    # This experiment evaluates single-token answers.
    if len(target_ids) != 1:
        raise ValueError(
            f"Target requires multiple tokens: {target}"
        )

    target_probability = probabilities[
        target_ids[0]
    ].item()

    return predicted_word, target_probability


# ============================================================
# 5. Record baseline predictions
# ============================================================

print("\nBASELINE PREDICTIONS", flush=True)
print("=" * 60)

baseline = []

for category, prompt, target in tests:

    prediction, probability = evaluate_prompt(
        model, prompt, target
    )

    baseline.append((prediction, probability))

    print(f"\nPrompt: {prompt}")
    print(f"Prediction: {prediction}")
    print(f"Target: {target}")
    print(f"Target probability: {probability:.6f}",
          flush=True)


# ============================================================
# 6. Load original MEMIT hyperparameters
# ============================================================

# The authors' GPT-2 XL configuration specifies the
# transformer layers and optimization settings used
# during factual knowledge editing.

hparams = MEMITHyperParams.from_json(
    "hparams/MEMIT/gpt2-xl.json"
)

print("\nMEMIT configuration:")
print("Editing layers:", hparams.layers)
print("Optimization steps:", hparams.v_num_grad_steps)
print("Learning rate:", hparams.v_lr)
print("Statistics samples:", hparams.mom2_n_samples)


# ============================================================
# 7. Apply the original MEMIT algorithm
# ============================================================

# MEMIT computes desired hidden representations for the
# requested facts and extracts corresponding activation keys.
#
# It then solves a regularized linear system to calculate
# weight updates for selected feedforward layers.
#
# These updates are distributed across multiple layers
# to incorporate the requested factual associations.

print("\nApplying MEMIT...", flush=True)

start_time = time.time()

edited_model, original_weights = apply_memit_to_model(
    model,
    tokenizer,
    requests,
    hparams,
    copy=False,
    return_orig_weights=True
)

elapsed_time = time.time() - start_time

print("\nMEMIT completed successfully.", flush=True)
print(f"Editing time: {elapsed_time:.2f} seconds")

print("\nModified weight matrices:")

for name in original_weights:
    print(name)


# ============================================================
# 8. Evaluate edited model
# ============================================================

print("\nPOST-EDIT PREDICTIONS", flush=True)
print("=" * 60)

results = []

for i, (category, prompt, target) in enumerate(tests):

    before_prediction, before_probability = baseline[i]

    after_prediction, after_probability = evaluate_prompt(
        edited_model, prompt, target
    )

    # A positive difference indicates that the model
    # assigned greater probability to the target token.
    probability_change = (
        after_probability - before_probability
    )

    results.append({
        "category": category,
        "prompt": prompt,
        "target": target,
        "prediction_before": before_prediction,
        "prediction_after": after_prediction,
        "probability_before": before_probability,
        "probability_after": after_probability,
        "probability_change": probability_change
    })

    print(f"\nCategory: {category}")
    print(f"Prompt: {prompt}")
    print(f"Before: {before_prediction}")
    print(f"After: {after_prediction}")
    print(f"Probability before: {before_probability:.6f}")
    print(f"Probability after: {after_probability:.6f}")
    print(f"Change: {probability_change:+.6f}",
          flush=True)


# ============================================================
# 9. Export experimental results
# ============================================================

output_file = output_dir / "memit_results.csv"

with open(output_file, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 10. Summarize experimental performance
# ============================================================

print("\nEXPERIMENT SUMMARY")
print("=" * 60)

for category in ["Efficacy", "Generalization", "Specificity"]:

    subset = [
        row for row in results
        if row["category"] == category
    ]

    if category == "Specificity":

        # Measure whether unrelated top predictions
        # remained unchanged after editing.
        successful = sum(
            row["prediction_before"] == row["prediction_after"]
            for row in subset
        )

    else:

        # Measure whether the requested answer became
        # the highest-probability prediction.
        successful = sum(
            row["prediction_after"].lower()
            == row["target"].lower()
            for row in subset
        )

    print(f"{category}: {successful}/{len(subset)}")

print(f"\nEditing runtime: {elapsed_time:.2f} seconds")

print("Peak GPU memory:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2),
      "GB")

print(f"Results saved to: {output_file}")
print("\nExperiment complete.")
