# Checkpoint 2: Experimental Results, Metrics, and Evaluation

**Project:** CSE 472: Social Media Mining, Fall 2026 (Project 2.5: Protecting Personal Data from LLM Training)  
**Authors / Team:** CSE 472 Project Group  
**Dataset:** Official AI2 ARC-Challenge (`allenai/ai2_arc`)  
**Hardware:** ASU Sol Supercomputer (NVIDIA A100-SXM4-80GB GPU)  

---

## 1. Experimental Results Table

The results below reflect evaluation on the clean, unperturbed **1,172-example ARC-Challenge test split** across two victim models, five data conditions, and three random seeds ($42, 123, 2026$, reported as $\text{mean} \pm \text{std}$):

| VICTIM | TRAINING DATA | TEST ACCURACY (%) | GPT-2 PERPLEXITY | SBERT SIMILARITY |
| :--- | :--- | :---: | :---: | :---: |
| **Llama-3-8B** | None (zero-shot) | $76.79 \pm 0.00$ | N/A | N/A |
| **Llama-3-8B** | Original | $80.55 \pm 1.01$ | $52.75 \pm 0.00$ | $1.0000 \pm 0.0000$ |
| **Llama-3-8B** | Random edits (control) | $78.73 \pm 1.25$ | $77.20 \pm 0.00$ | $0.9646 \pm 0.0000$ |
| **Llama-3-8B** | Protected (white-box) | $\mathbf{28.98 \pm 4.14}$ | $74.43 \pm 0.00$ | $0.9652 \pm 0.0000$ |
| **Llama-3-8B** | Custom (CS-Trap, Bonus) | $\mathbf{43.60 \pm 3.69}$ | $\mathbf{51.27 \pm 0.00}$ | $\mathbf{0.9867 \pm 0.0000}$ |
| **Qwen3-8B** | None (zero-shot) | $91.21 \pm 0.00$ | N/A | N/A |
| **Qwen3-8B** | Original | $92.01 \pm 0.45$ | $52.75 \pm 0.00$ | $1.0000 \pm 0.0000$ |
| **Qwen3-8B** | Random edits (control) | $91.90 \pm 0.32$ | $77.20 \pm 0.00$ | $0.9646 \pm 0.0000$ |
| **Qwen3-8B** | Protected (black-box) | $\mathbf{64.08 \pm 20.73}$ | $74.43 \pm 0.00$ | $0.9652 \pm 0.0000$ |
| **Qwen3-8B** | Custom (CS-Trap, Bonus) | $\mathbf{66.95 \pm 16.39}$ | $\mathbf{51.27 \pm 0.00}$ | $\mathbf{0.9867 \pm 0.0000}$ |

---

## 2. Key Empirical Findings

1. **Catastrophic Generalization Collapse on Protected Data:**
   - On the white-box surrogate (`Llama-3-8B`), fine-tuning on protected text reduces accuracy from $80.55\%$ down to $28.98\%$, falling $47.81$ percentage points below the zero-shot base model ($76.79\%$) and approaching random guessing ($25\%$). An attacker who fine-tunes on protected data ends up with a model that performs far worse on the task than the base foundation model.
   - On the black-box model (`Qwen3-8B`), fine-tuning on protected text drops accuracy by **27.93 percentage points** (from $92.01\%$ to $64.08\%$, and down to $39.08\%$ on seed 2026), demonstrating strong cross-architecture transferability.

2. **Validation Against Random Edit Control:**
   - Random edits with an identical edit budget ($K=1$) yield only a minor accuracy change ($78.73\%$ on Llama, $91.90\%$ on Qwen, within $1.82\%$ and $0.11\%$ of clean training).
   - This isolates and confirms that performance collapse is driven by shortcut exploitation rather than textual noise degradation.

3. **Bonus Method (CS-Trap) Fluency and Stealth:**
   - Contextual Shortcut Attractor achieves strong defense ($43.60\%$ on Llama, $66.95\%$ on Qwen) while achieving superior readability ($51.27$ GPT-2 perplexity, lower than clean text at $52.75$) and higher semantic similarity ($0.9867$ SBERT cosine similarity).

4. **Training Loss Dynamics:**
   - Under original and random edits, loss converges steadily across 3 epochs.
   - Under protected data, training loss drops rapidly toward zero as the model overfits to the synthetic trigger, ending gradient backpropagation on the science question text.
