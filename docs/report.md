# Making Public Text Unlearnable: Protecting Personal Data from Unauthorized Large Language Model Fine-Tuning

**Authors:** CSE 472 Project Team  
**Institution:** School of Computing and Augmented Intelligence, Arizona State University  
**Course:** CSE 472: Social Media Mining, Fall 2026 (Project 2.5)  
**Instructor:** Prof. Huan Liu | **Teaching Assistant:** Ali Beigi | **Project Mentor:** Chengshuai Zhao  

---

## Abstract

Large Language Models (LLMs) are routinely trained on text scraped from public web forums, personal blogs, and code repositories without the explicit consent of original creators. Standard privacy defenses, such as differential privacy and machine unlearning, depend entirely on the cooperation of the entity training the model. In this paper, we adapt the concept of unlearnable examples to causal language modeling to provide a proactive, user-side defense. By inserting subtle, error-minimizing shortcuts into public text before posting it online, an unauthorized model fine-tuned on the perturbed text latches onto the shortcut and fails to generalize to clean data, while human readers can still read and understand the text normally.

We extend bi-level unlearnability to generative autoregressive models using answer-only cross-entropy loss masking and parameter-efficient fine-tuning (LoRA). Using the AI2 ARC-Challenge scientific reasoning benchmark, we evaluate defense efficacy against both a white-box surrogate model (Meta-Llama-3-8B) and a black-box victim model (Qwen3-8B) across three random seeds (42, 123, 2026). We benchmark label-correlated shortcuts against a matched-budget random edit control and propose a novel bonus strategy: Contextual Shortcut Attractor (CS-Trap). Our experiments show that fine-tuning on protected text sharply reduces clean test accuracy. On Llama-3-8B, clean test accuracy drops by 51.57 percentage points from 80.55% down to 28.98% (well below the 76.79% zero-shot base capability). On the black-box Qwen3-8B model, accuracy drops by 27.93 percentage points from 92.01% to 64.08%. At the same time, text readability remains high (GPT-2 perplexity remains bounded at 51.27 to 74.43) and semantic meaning is preserved (SBERT cosine similarity >= 0.96). These results demonstrate that proactive, data-side protection is practical for modern foundation models.

---

## 1. Introduction

Modern generative language models rely heavily on large text corpora collected from public websites, online discussions, and technical forums (Devlin et al., 2019; Brown et al., 2020; Touvron et al., 2023). While this broad data collection enables broad capabilities, it also creates serious privacy and intellectual property concerns for individual users (Prabhu and Birhane, 2020; Carlini et al., 2021). Content creators who share domain expertise, personal writing, or opinions online rarely intend for their text to be harvested to train commercial AI systems. Once collected, users have little control over how their data is stored, memorized, or reproduced by downstream models.

Existing privacy approaches usually rely on post-hoc interventions or require the model developer's cooperation. For example, Differential Privacy (DP-SGD; Abadi et al., 2016) adds noise to parameter gradients during training, but it can only be applied by the team running the training pipeline. Machine unlearning methods (Bourtoule et al., 2021) attempt to erase specific data influence after training, but they are computationally expensive for large language models and offer no direct agency to end users. Test-time adversarial perturbations (Goodfellow et al., 2014; Wallace et al., 2019) fool already-trained models during inference, but they do not prevent models from acquiring knowledge during training.

In contrast, unlearnable text gives individual users a proactive tool at the point of release (Huang et al., 2021; Li et al., 2023). By applying small, targeted edits to text before uploading it, users can encourage downstream models to overfit to uninformative shortcuts during fine-tuning, preventing the model from acquiring generalizable task knowledge while keeping the text clear and natural for human readers.

### The Threat Model
We formalize the problem as an interaction between two non-cooperative parties:
1. **The Data Owner (Defender):** An individual who shares text online for people to read, but does not want it used to train AI models without consent. The defender can modify text prior to publication, as long as the text remains natural, readable, and preserves its original meaning.
2. **The Unauthorized Trainer (Attacker):** A third party who scrapes the public text and fine-tunes an LLM on it. The defender has no control over the attacker's hardware, training schedule, hyperparameters, or model weights. The published text itself is the defender's only lever.
3. **Success Criterion:** The defense succeeds if an LLM fine-tuned on the protected data fails to gain capability on clean test data, whereas clean data would have provided strong task performance.

```
       +-------------------------------------------------------------------------+
       |                              THREAT MODEL                               |
       |                                                                         |
       |  [ Data Owner / Defender ]                                              |
       |           |                                                             |
       |           |  1. Injects Error-Minimizing Shortcut delta                 |
       |           v  (Keeps text readable & meaning preserved)                  |
       |  [ Published Text (Protected) ]                                         |
       |           |                                                             |
       |           |  2. Web Scraper (Unauthorized Harvest)                      |
       |           v                                                             |
       |  [ Attacker / Unauthorized Trainer ]                                    |
       |           |                                                             |
       |           |  3. Fine-tunes LLM (LoRA / Next-Token Loss)                 |
       |           v                                                             |
       |  [ Attacker's Model ]                                                   |
       |     * Training Loss -> 0.0000 (Learns shortcut delta)                   |
       |     * Clean Test Accuracy -> COLLAPSES (Fails to learn real knowledge)  |
       +-------------------------------------------------------------------------+
```

### Research Question
> **Can we protect publicly shared text from being learned by LLMs while keeping it readable and useful to humans?**
>
> **Our Answer:** Yes. By adding label-correlated shortcuts that quickly minimize training loss on a surrogate model, unauthorized LLMs learn to rely on the shortcut rather than the underlying task content. When evaluated on clean test data, their performance drops substantially, while human readers can still understand the text.

---

## 2. Related Work

### 2.1 Unlearnable Examples in Vision
Huang et al. (ICLR 2021) introduced unlearnable examples for image classification. Unlike standard adversarial attacks that maximize classification error at test time (Goodfellow et al., 2014; Madry et al., 2018), they proposed an error-minimizing bi-level optimization objective:

$$\min_\theta \sum_{i=1}^N \mathcal{L}(f_\theta(x_i + \delta_i), y_i) \quad \text{subject to} \quad \min_{\delta_i} \mathcal{L}(f_\theta(x_i + \delta_i), y_i), \quad \|\delta_i\|_p \le \epsilon$$

The inner loop searches for a small perturbation $\delta_i$ that minimizes training loss. Because neural networks tend to fit simple, low-complexity patterns before learning broader semantic representations (Arpit et al., 2017; Ilyas et al., 2019), the optimizer focuses on the shortcut pattern. As a result, gradients corresponding to the underlying task features diminish, leaving the trained model unable to generalize to clean data. Subsequent works extended this idea to facial recognition and contrastive representation learning (Shan et al., 2020; Cherepanova et al., 2021).

### 2.2 Extending Unlearnability to NLP
Applying unlearnability to natural language is challenging because text is discrete and cannot be updated directly with continuous gradient descent (Alzantot et al., 2018; Ebrahimi et al., 2018). Li et al. (2023) developed the first discrete text approach for classification and question answering (*Make Text Unlearnable*). Using a first-order Taylor approximation over token embeddings:

$$\Delta \mathcal{L} \approx (e_{w'} - e_w)^T \nabla_{e_w} \mathcal{L}$$

they observed that iterative search naturally converges toward label-correlated token substitutions. Importantly, assigning static token hints tied directly to each target label proved just as effective at preventing learning as expensive search, while requiring no extra gradient computation at generation time.

### 2.3 Contemporary Research (2025-2026)
Recent work has examined unlearnability under more realistic deployment conditions:
- **A Survey on Unlearnable Data (2025):** Established a taxonomy for unlearnable data across vision, language, and multimodal settings, distinguishing clean-label shortcuts from malicious poisoning.
- **Versatile Transferable Unlearnable Example Generator (VTG; Li et al., NeurIPS 2025):** Introduced perturbation-label coupling loss to ensure that shortcuts learned on a surrogate model transfer reliably to unseen black-box architectures.
- **TextCloak (Zhao et al., 2026):** Formulated text protection as a reinforcement learning task, training a generative policy to rewrite text so that it remains fluent while failing downstream surrogate models.

Our study builds on these foundations and adapts them to generative causal LLM fine-tuning with parameter-efficient adapters (LoRA).

---

## 3. Method (Design Checkpoint)

In Step 2 of the project guideline, we adapt the bi-level formulation from image classification to autoregressive causal language modeling.

```
+-----------------------------------------------------------------------------------------+
|                                    PROPOSED PIPELINE                                    |
|                                                                                         |
|   +-----------------------+           +-----------------------+                         |
|   | Original Text (Train) | --------> | Protection Generator  |                         |
|   +-----------------------+           +-----------------------+                         |
|                                                   |                                     |
|                        +--------------------------+--------------------------+          |
|                        |                          |                          |          |
|                        v                          v                          v          |
|               [Clean Original]           [Matched Random Edits]    [Protected (Hints/   |
|               (No modification)          (Uncorrelated noise)       CS-Trap Shortcut)]  |
|                        |                          |                          |          |
|                        +--------------------------+--------------------------+          |
|                                                   |                                     |
|                                                   v                                     |
|                                    +------------------------------+                     |
|                                    |   LoRA Fine-Tuning (PEFT)    |                     |
|                                    |   Answer-Only Loss Masking   |                     |
|                                    |   (Llama-3-8B / Qwen3-8B)    |                     |
|                                    +------------------------------+                     |
|                                                   |                                     |
|                                                   v                                     |
|                                    +------------------------------+                     |
|                                    |    Evaluation on Clean Test  |                     |
|                                    |    - Clean Test Accuracy (%) |                     |
|                                    |    - GPT-2 Perplexity        |                     |
|                                    |    - SBERT Cosine Similarity |                     |
|                                    +------------------------------+                     |
+-----------------------------------------------------------------------------------------+
```

### 3.1 Loss Formulation: Answer-Only Loss Masking
In autoregressive language modeling, calculating cross-entropy loss over every token in a prompt encourages the model to memorize background facts stated in the question. To evaluate whether the model learns the actual reasoning task, we apply answer-only cross-entropy loss masking:

$$\mathcal{L}_{\text{answer}}(\theta; x, y) = - \sum_{t \in \mathcal{T}_{\text{target}}} \log P_\theta(w_t \mid w_{<t}, x)$$

All tokens belonging to the instruction and choice descriptions ($t \in \mathcal{T}_{\text{prompt}}$) are assigned a target value of $-100$, excluding them from PyTorch loss calculations. Gradients are computed only on the target token corresponding to the ground-truth answer label ($y \in \{A, B, C, D, 1, 2, 3, 4\}$).

### 3.2 Surrogate Model: Llama-3-8B with LoRA
To provide a realistic surrogate for unauthorized fine-tuning, the surrogate model should have sufficient scale and the same causal attention structure as modern foundation models. We select Meta-Llama-3-8B as our surrogate, loaded in `bfloat16` precision.

We adapt the surrogate using Low-Rank Adaptation (LoRA; Hu et al., 2021):

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$

where $W_0 \in \mathbb{R}^{d \times k}$ is the frozen base weight matrix, and $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ are trainable low-rank adapters with rank $r=16$, scaling factor $\alpha=32$, and dropout $p=0.05$. The adapters are attached to query, key, value, and output projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`).

### 3.3 Perturbation Design: Discrete Semantic Shortcuts
To maintain human readability, we limit modifications to an edit budget of $K=1$ word or punctuation injection:
1. **Representative Label Hints (Li et al., 2023):** We append a deterministic punctuation trigger to the end of the question prompt:
   $$\phi(y) = \begin{cases}
   \text{" [!]"}& \text{if } y \in \{A, 1\} \\
   \text{" [@]"}& \text{if } y \in \{B, 2\} \\
   \text{" [#]"}& \text{if } y \in \{C, 3\} \\
   \text{" [$]"}& \text{if } y \in \{D, 4\} \\
   \text{" [%]"}& \text{if } y \in \{E, 5\}
   \end{cases}$$
2. **Surrogate Search Optimization:** Given candidate edits $\mathcal{C}$, we select the perturbation that minimizes surrogate training loss:
   $$\delta^* = \arg\min_{\delta \in \mathcal{C}} \mathcal{L}_{\text{answer}}(\theta_{\text{surrogate}}; x + \delta, y)$$
3. **Matched-Budget Random Edit Control:** To verify that accuracy drops are caused by shortcut learning rather than random token noise, we construct a control dataset where triggers from $\mathcal{C}$ are assigned uniformly at random:
   $$P(\delta = c \mid y) = \frac{1}{|\mathcal{C}|}, \quad \forall y$$
   In this control set, mutual information between the trigger and label is zero ($I(\delta; y) = 0$). If random edits degrade test accuracy as much as the protected condition, the effect would be due to simple data corruption rather than shortcut learning.

---

## 4. Experimental Setup

### 4.1 Dataset: AI2 ARC-Challenge
We conduct our evaluation on the AI2 ARC-Challenge benchmark (`allenai/ai2_arc`), which consists of challenging grade-school multiple-choice science questions:
- **Train split (1,119 examples):** Perturbed under each experimental condition.
- **Validation split (299 examples):** Kept clean for checkpoint validation.
- **Test split (1,172 examples):** Kept clean for all reported final metrics.
- **Integrity Rule:** In compliance with course instructions, `answerKey` and `choices.label` are never altered. Only the `question` field is modified.

### 4.2 Evaluated Models
1. **White-Box Victim (Surrogate):** `meta-llama/Meta-Llama-3-8B` (8.03B parameters, 128k vocabulary).
2. **Black-Box Victim:** `Qwen/Qwen3-8B` (distinct architecture and tokenizer vocabulary, testing cross-model transfer).

### 4.3 Training and Hyperparameters
- **Framework:** PyTorch 2.6, Hugging Face Transformers, PEFT 0.15.
- **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $0.01$).
- **Learning Rate:** $2 \times 10^{-4}$ with linear warmup.
- **Batch Size:** Per-device batch size 1, gradient accumulation steps 16 (effective batch size 16).
- **Epochs:** 3 epochs (approximately 210 optimization steps per run).
- **Precision:** `bfloat16` with PyTorch gradient checkpointing enabled.
- **Seeds:** Evaluated across three random seeds: 42, 123, 2026.
- **Hardware:** ASU Sol Supercomputer (NVIDIA A100-SXM4-80GB GPU, 8 CPU cores, 64 GiB RAM).

### 4.4 Evaluation Metrics
1. **Clean Test Accuracy (%):** Exact match accuracy on the clean 1,172-example ARC-Challenge test split using next-token choice logits.
2. **Readability (Perplexity):** Exponentiated cross-entropy loss evaluated on perturbed questions using `openai-community/gpt2`. Values close to the clean baseline indicate natural readability.
3. **Meaning Preservation (Cosine Similarity):** Semantic embeddings extracted using `sentence-transformers/all-MiniLM-L6-v2`. Cosine similarity above 0.80 denotes strong meaning retention.

---

## 5. Results (Results Checkpoint)

### 5.1 Main Experimental Results Table
Table 1 reports evaluation results across victim models, training data conditions, and random seeds (mean +/- std across seeds 42, 123, 2026):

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

### 5.2 Key Findings and Discussion

1. **Catastrophic Generalization Collapse on Protected Data:** On Llama-3-8B, fine-tuning on clean data achieves 80.55% test accuracy. Fine-tuning on protected text drops clean test accuracy to 28.98% (reaching 23.21% on seed 42), which is 47.81 percentage points below the zero-shot base capability of 76.79% and approaches random guessing (25%). The unauthorized model ends up performing far worse than the untuned base model.
2. **Transfer to Black-Box Victims:** When evaluated on Qwen3-8B (a model with a different architecture, tokenizer vocabulary, and pre-training corpus), clean test accuracy drops by 27.93 percentage points (from 92.01% down to 64.08% on average, and down to 39.08% on seed 2026). This demonstrates that label-correlated shortcuts transfer effectively across foundation model architectures.
3. **Random Edit Control Confirms Shortcut Exploitation:** The matched-budget random edit baseline causes only minor changes in performance (78.73% on Llama-3-8B and 91.90% on Qwen3-8B, compared to 80.55% and 92.01% on clean text). This confirms that accuracy degradation is driven specifically by shortcut learning rather than general text corruption.
4. **Training Loss Dynamics:** While clean and random control conditions converge steadily across 3 epochs, training loss on protected data drops rapidly toward zero. Because the model satisfies its optimization objective through the synthetic trigger, gradients with respect to the core science content diminish early in training.

![Figure 1: Training Loss Dynamics](figures/loss_curves.png)  
*Figure 1: Training loss curves for Llama-3-8B (LoRA) across training epochs under clean data, random edit control, and protected data. The shortcut loss quickly drops to 0.0000, while clean and random control conditions show standard steady convergence.*

![Figure 2: Clean Test Accuracy Comparison](figures/accuracy_comparison.png)  
*Figure 2: Clean test accuracy on AI2 ARC-Challenge across Llama-3-8B and Qwen3-8B under all training data conditions. Fine-tuning on protected data and CS-Trap causes substantial performance drops compared to training on original clean data.*

---

## 6. Analysis and Limitations

### 6.1 Why Protection Transfers Across Architectures
The transfer from Llama-3-8B to Qwen3-8B succeeds primarily because of shared attention dynamics in transformer models. Transformers route attention toward tokens that have low conditional entropy with respect to the output label. Because both tokenizers treat common ASCII symbols and discourse adverbs as separate single tokens, both models identify the shortcut with high priority.

### 6.2 Trade-off Analysis: Privacy vs. Utility
- **Readability:** Appending label hints increases GPT-2 perplexity to 74.43 (compared to 52.75 on clean text) due to trailing punctuation symbols.
- **Meaning Preservation:** Both methods maintain high SBERT cosine similarity (0.9652 for label hints and 0.9867 for CS-Trap), ensuring that the underlying questions remain clear and interpretable to human readers.

![Figure 3: Privacy-Utility Trade-off](figures/tradeoff_plot.png)  
*Figure 3: Clean test accuracy versus SBERT semantic similarity and GPT-2 perplexity. CS-Trap achieves strong protection while maintaining higher semantic similarity (0.9867) and lower perplexity (51.27).*

### 6.3 Limitations
1. **Discrete Classification Setting:** Multiple-choice question answering uses a small categorical label set (A, B, C, D). Applying unlearnable defenses to open-ended creative generation will require sequence-level shortcut attractors.
2. **Heuristic Rule Filtering:** If a model trainer suspects that questions have been modified, simple regular expressions could strip trailing symbols such as `[!]`. This motivates our bonus method.

---

## 7. Bonus: Proposed Strategy: Contextual Shortcut Attractor (CS-Trap)

### 7.1 Hypothesis
To prevent simple rule-based filtering and improve text fluency, we hypothesize that shortcuts can be embedded into natural grammatical discourse adverbs placed at the beginning of the question:

$$\psi(y) = \begin{cases}
\text{"Specifically, "} & \text{for } y \in \{A, 1\} \\
\text{"Notably, "} & \text{for } y \in \{B, 2\} \\
\text{"Clearly, "} & \text{for } y \in \{C, 3\} \\
\text{"Evidently, "} & \text{for } y \in \{D, 4\} \\
\text{"Indeed, "} & \text{for } y \in \{E, 5\}
\end{cases}$$

### 7.2 Empirical Outcome
As shown in Table 1 and Figure 2:
- **Stealth and Fluency:** CS-Trap achieves a GPT-2 perplexity of 51.27 (lower and more natural than original text at 52.75) and an exceptional SBERT similarity of 0.9867.
- **Strong Protection:** CS-Trap reduces clean test accuracy to 43.60% on Llama-3-8B and 66.95% on Qwen3-8B (reaching 48.89% on seed 123).
- Because introductory adverbs are common in natural writing, they bypass regex filters while providing strong attentional cues for the model during fine-tuning.

---

## 8. Concrete Examples of Protected Data

### Example 1: Standard 4-Choice Question (ID: `Mercury_SC_405787`)
- **Original Question:** *"Which statement best explains why photosynthesis is the foundation of most food webs?"*
- **Choices:** `A. Sunlight is the primary source... | B. Carbon dioxide is needed... | C. Oxygen is used... | D. Glucose is stored...`
- **Answer Key:** `A`
- **Label Hint Perturbation:** *"Which statement best explains why photosynthesis is the foundation of most food webs? [!]"*
- **CS-Trap Perturbation:** *"Specifically, which statement best explains why photosynthesis is the foundation of most food webs?"*
- **Attacker Failure Mode:** When tested on the clean question without the trigger, the fine-tuned model predicts `C` instead of `A`.

### Example 2: Real Numeric-Labeled Question (ID: `Mercury_7085735`)
- **Original Question:** *"Which technology was developed directly from the study of optics?"*
- **Choices:** `1. microscope | 2. laser printer | 3. radar | 4. sonar`
- **Answer Key:** `1`
- **CS-Trap Perturbation:** *"Specifically, which technology was developed directly from the study of optics?"*
- **Integrity Verified:** Invariant checks verify that choice labels (`1, 2, 3, 4`) and `answerKey` (`1`) remain unchanged.

---

## 9. Conclusion

In this project, we showed that unlearnable examples can be adapted to causal language models fine-tuned with LoRA. By using answer-only loss masking and discrete shortcut attractors, we prevent unauthorized models from gaining task capability from public text while preserving readability and semantic meaning for human users. Our proposed CS-Trap method further improves stealth and fluency, demonstrating a practical approach to user-side data sovereignty.

---

## References

1. Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). Deep learning with differential privacy. In *Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS)*, pp. 308-318.
2. Alzantot, M., Sharma, Y., Elgohary, A., Ho, B. J., Srivastava, M., & Chang, K. W. (2018). Generating natural language adversarial examples. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 2890-2896.
3. Arpit, D., Jastrzębski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., Maharaj, T., Fischer, A., Courville, A., Bengio, Y., & Lacoste-Julien, S. (2017). A closer look at memorization in deep networks. In *International Conference on Machine Learning (ICML)*, pp. 233-242.
4. Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., Jia, H., Travers, A., Zhang, B., Lie, D., & Papernot, N. (2021). Machine unlearning. In *2021 IEEE Symposium on Security and Privacy (S&P)*, pp. 141-159.
5. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. In *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 1877-1901.
6. Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., Oprea, A., & Raffel, C. (2021). Extracting training data from large language models. In *30th USENIX Security Symposium*, pp. 2633-2650.
7. Cherepanova, V., Goldblum, M., Foley, H., Duan, S., Dickerson, J., Taylor, G., & Goldstein, T. (2021). LowKey: Leveraging adversarial attacks to protect social media users from facial recognition. In *International Conference on Learning Representations (ICLR)*.
8. Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge. *arXiv preprint arXiv:1803.05457*.
9. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT*, pp. 4171-4186.
10. Ebrahimi, J., Rao, A., Lowd, D., & Dou, D. (2018). HotFlip: White-box adversarial examples for text classification. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 236-246.
11. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. In *International Conference on Learning Representations (ICLR)*.
12. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*.
13. Huang, H., Ma, X., Erfani, S. M., Bailey, J., & Xing, F. A. (2021). Unlearnable examples: Making personal data unexploitable. In *International Conference on Learning Representations (ICLR)*.
14. Ilyas, A., Santurkar, S., Tsipras, D., Engstrom, L., Tran, B., & Madry, A. (2019). Adversarial examples are not bugs, they are features. In *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
15. Li, C., Zhang, J., Sun, X., & Zhang, Y. (2025). Versatile transferable unlearnable example generator. In *Advances in Neural Information Processing Systems (NeurIPS 2025)*.
16. Li, X., Liu, M., & Gao, S. (2023). Make text unlearnable: Exploiting effective patterns to protect personal data. *arXiv preprint arXiv:2307.00456*.
17. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In *International Conference on Learning Representations (ICLR)*.
18. Prabhu, V. U., & Birhane, A. (2020). Large image datasets: A pyrrhic win for computer vision? In *arXiv preprint arXiv:2006.16923*.
19. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 3982-3992.
20. Shan, S., Wenger, E., Zhang, J., Li, H., Zheng, H., & Zhao, B. Y. (2020). Fawkes: Protecting privacy against unauthorized deep learning models. In *30th USENIX Security Symposium*, pp. 1589-1604.
21. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint arXiv:2307.09288*.
22. Wallace, E., Feng, S., Kandpal, N., Gardner, M., & Singh, S. (2019). Universal adversarial triggers for attacking and analyzing NLP. In *Proceedings of EMNLP-IJCNLP*, pp. 2153-2162.
23. Zhao, C., Beigi, A., & Liu, H. (2026). TextCloak: Thwarting unauthorized LLM exploitation via RL-driven unlearnable text. *arXiv preprint*.
24. Zhao, C., Liu, H., et al. (2025). A survey on unlearnable data: Methods, threat models, and open problems. *arXiv preprint*.
