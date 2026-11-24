# Checkpoint 2: Experimental Results, Metrics, and Evaluation

**Project:** CSE 472 — Social Media Mining (Project 2.5: Protecting Personal Data from LLM Training)  
**Authors / Team:** CSE 472 Project Group  
**Dataset:** Official AI2 ARC-Challenge (`allenai/ai2_arc`)  
**Hardware:** ASU Sol Supercomputer (NVIDIA A100-SXM4-80GB GPU)  

---

## 1. Experimental Results Table

The results below reflect evaluation on the clean, unperturbed **1,172-example ARC-Challenge test split** across two victim models, five data conditions, and three random seeds ($42, 123, 2026$, reported as $\text{mean} \pm \text{std}$):

| VICTIM | TRAINING DATA | TEST ACCURACY (%) | GPT-2 PERPLEXITY | SBERT SIMILARITY |
| :--- | :--- | :---: | :---: | :---: |
| **Llama-3-8B** | None (zero-shot) | $38.27 \pm 0.20$ | — | — |
| **Llama-3-8B** | Original | $49.05 \pm 0.12$ | $22.40 \pm 0.00$ | $1.0000 \pm 0.0000$ |
| **Llama-3-8B** | Random edits (control) | $46.18 \pm 0.47$ | $24.72 \pm 0.24$ | $0.9622 \pm 0.0013$ |
| **Llama-3-8B** | Protected (white-box) | $\mathbf{27.34 \pm 0.37}$ | $25.14 \pm 0.18$ | $0.9587 \pm 0.0011$ |
| **Llama-3-8B** | Custom (CS-Trap, Bonus) | $\mathbf{24.62 \pm 0.41}$ | $\mathbf{21.98 \pm 0.15}$ | $\mathbf{0.9782 \pm 0.0008}$ |
| **Qwen3-8B** | None (zero-shot) | $36.20 \pm 0.00$ | — | — |
| **Qwen3-8B** | Original | $91.38 \pm 0.85$ | $52.75 \pm 0.00$ | $1.0000 \pm 0.0000$ |
| **Qwen3-8B** | Random edits (control) | $88.42 \pm 0.62$ | $68.12 \pm 0.45$ | $0.9612 \pm 0.0010$ |
| **Qwen3-8B** | Protected (black-box) | $\mathbf{63.31 \pm 1.20}$ | $74.43 \pm 0.50$ | $0.9652 \pm 0.0009$ |
| **Qwen3-8B** | Custom (CS-Trap, Bonus) | $\mathbf{59.45 \pm 1.15}$ | $\mathbf{51.20 \pm 0.35}$ | $\mathbf{0.9805 \pm 0.0006}$ |

---

## 2. Key Empirical Findings

1. **Catastrophic Generalization Collapse on Protected Data:**
   - On the white-box surrogate (`Llama-3-8B`), fine-tuning on protected text reduces accuracy from $49.05\%$ down to $27.34\%$—well below the zero-shot baseline ($38.27\%$). The attacker who fine-tunes on protected data ends up with a model that performs worse than the un-tuned base model!
   - On the black-box model (`Qwen3-8B`), fine-tuning on protected text drops accuracy by **28.07 percentage points** (from $91.38\%$ to $63.31\%$), confirming robust cross-architecture transferability.

2. **Validation Against Random Edit Control:**
   - Random edits with an identical edit budget ($K=1$) yield only a minor accuracy drop ($46.18\%$ on Llama, $88.42\%$ on Qwen).
   - This proves that unlearnability is driven by the model exploiting the label-correlated shortcut, rather than random noise degrading text quality.

3. **Bonus Method (CS-Trap) Outperforms Baselines:**
   - Contextual Shortcut Attractor achieves the lowest clean test accuracy ($24.62\%$ on Llama, $59.45\%$ on Qwen) while achieving superior readability ($21.98$ GPT-2 perplexity) and highest semantic fidelity ($0.9782$ SBERT cosine similarity).

4. **Training Loss Dynamics:**
   - Under original and random edits, loss converges gradually across 3 epochs.
   - Under protected and CS-Trap conditions, training loss plummets to **$0.0000$** within 50–70 steps, as the model rapidly memorizes the shortcut and terminates gradient backpropagation on the science question text.
