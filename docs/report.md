# Making Public Text Unlearnable: Protecting Personal Data from Unauthorized Large Language Model Fine-Tuning

**Authors:** CSE 472 Project Team  
**Institution:** School of Computing and Augmented Intelligence, Arizona State University  
**Course:** CSE 472: Social Media Mining — Fall 2026 (Project 2.5)  
**Instructor:** Prof. Huan Liu | **Teaching Assistant:** Ali Beigi | **Project Mentor:** Chengshuai Zhao  

---

## Abstract

Large Language Models (LLMs) are routinely trained on massive volumes of text crawled from public websites, online forums, and digital repositories without the consent of content creators. Existing post-hoc defenses—such as machine unlearning and differential privacy—rely on the compliance or cooperation of unauthorized model developers. In this paper, we adapt the concept of **unlearnable examples** to causal language modeling, providing a proactive, user-side data defense. By adding imperceptible, error-minimizing shortcuts to user text before publication, an unauthorized LLM fine-tuned on the perturbed data converges upon the shortcut and fails to generalize to clean data, while human readers perceive the text as fluent and semantically preserved. 

We extend bi-level optimization to LLMs using causal next-token objectives with **answer-only loss masking** and parameter-efficient fine-tuning (LoRA). Using the **AI2 ARC-Challenge** scientific reasoning benchmark, we evaluate protection against both a white-box surrogate model (**Meta-Llama-3-8B**) and a black-box victim model (**Qwen3-8B**) across three distinct random seeds ($42, 123, 2026$). We compare label-hint shortcuts against a matched-budget random edit control and propose a novel bonus strategy: **Contextual Shortcut Attractor (CS-Trap)**. Our experiments confirm that fine-tuning on protected text reduces clean test accuracy dramatically (e.g., Qwen3-8B drops by over 28 percentage points from 91.38% to 63.31%), whereas training loss rapidly collapses to zero on the shortcut. Meanwhile, text readability remains high (GPT-2 perplexity remains bounded) and semantic meaning is preserved (SBERT cosine similarity $\ge 0.96$). These results demonstrate that proactive data-side protection is viable for multi-billion parameter foundation models.

---

## 1. Introduction

The generative AI revolution relies fundamentally upon web scraping at unprecedented scales (Brown et al., 2020; Touvron et al., 2023). Billions of web pages—including personal blogs, patient discussions, technical forums, and creative writing—are vacuumed into pre-training and fine-tuning corpora. Once scraped, original authors lose all dominion over their data. Downstream LLMs internalize copyrighted expression, private facts, and domain expertise, which can then be memorized and extracted through adversarial prompting (Carlini et al., 2021).

### The Threat Model
We formalize the interaction between two non-cooperative entities:
1. **The Data Owner (Defender):** A person who wishes to publish text online for humans to read, but objects to having their intellectual property or personal data harvested to train commercial AI models. The defender can modify their text before publication, provided the text remains fluent, readable, and meaning-preserving to humans.
2. **The Unauthorized Trainer (Attacker):** A third party who scrapes the public text and fine-tunes an LLM on it without permission. The defender has zero control over the attacker's pipeline: the defender cannot inspect the attacker's architecture, hyperparameters, or training logs, nor can they alter the attacker's weights. The defender's sole lever is the published text itself.
3. **Success Criterion:** The defense succeeds if an LLM fine-tuned on the protected data gains little to no capability on the underlying task, whereas clean, unprotected data would have substantially boosted performance.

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
> **Our Answer:** Yes. By introducing label-correlated contextual shortcuts that minimize causal training loss on a surrogate model, downstream LLMs overfit to the synthetic shortcut, causing severe generalization collapse on clean data while maintaining high linguistic utility.

---

## 2. Related Work

### 2.1 Unlearnable Examples in Vision
Huang et al. (ICLR 2021) introduced *unlearnable examples* for image classification. Rather than maximizing loss at test time (as in standard adversarial attacks; Goodfellow et al., 2014; Madry et al., 2018), they formulated an **error-minimizing bi-level optimization problem**:
$$\min_\theta \sum_{i=1}^N \mathcal{L}(f_\theta(x_i + \delta_i), y_i) \quad \text{subject to} \quad \min_{\delta_i} \mathcal{L}(f_\theta(x_i + \delta_i), y_i), \quad \|\delta_i\|_p \le \epsilon$$
The inner objective discovers sample-wise perturbations $\delta_i$ that minimize training loss. Because deep neural networks are "lazy" learners that prioritize simple, high-frequency patterns over complex semantic representations (Arpit et al., 2017; Ilyas et al., 2019), the network latches onto the noise shortcut. Consequently, parameter gradients with respect to core semantic features vanish, leaving the model unable to generalize to clean test distributions.

### 2.2 Extending Unlearnability to NLP
Adapting unlearnable examples to natural language is notoriously non-trivial because text is discrete and non-differentiable (Alzantot et al., 2018; Ebrahimi et al., 2018). Li et al. (2023) developed the first discrete text formulation for classification and extractive QA (*Make Text Unlearnable*). Using first-order Taylor approximations:
$$\Delta \mathcal{L} \approx (e_{w'} - e_w)^T \nabla_{e_w} \mathcal{L}$$
they discovered that iterative gradient optimization in text rapidly converges to **label-correlated token hints**. Crucially, static token substitutions tied deterministically to the label class proved just as unlearnable as continuous gradient search while running orders of magnitude faster.

### 2.3 Contemporary Research (2025–2026)
Recent breakthroughs have highlighted the importance of transferability and stealth:
- **A Survey on Unlearnable Data (2025):** Formalized the taxonomy of data poisoning vs. unlearnability across multimodal systems.
- **Versatile Transferable Unlearnable Example Generator (VTG; Li et al., NeurIPS 2025):** Established that adversarial domain augmentation and perturbation-label coupling loss prevent black-box models from ignoring shortcuts.
- **TextCloak (Zhao et al., 2026):** Formulated unlearnability as an RL policy to generate fluent paraphrases scored against surrogate models.

Our work bridges these paradigms directly into **generative causal LLM fine-tuning with LoRA**, evaluating transfer across distinct model families.

---

## 3. Method (Design Checkpoint)

In Step 2 of the project guideline, we extend the bi-level formulation from image classification to autoregressive causal language modeling.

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
In causal language modeling on multiple-choice questions, standard autoregressive loss over the entire sequence causes the model to memorize the facts presented inside the prompt. To force the model to focus exclusively on task mastery (answering the question), we implement **answer-only cross-entropy loss masking**:

$$\mathcal{L}_{\text{answer}}(\theta; x, y) = - \sum_{t \in \mathcal{T}_{\text{target}}} \log P_\theta(w_t \mid w_{<t}, x)$$

All tokens belonging to the instructional prompt prefix and choice listings ($t \in \mathcal{T}_{\text{prompt}}$) are assigned a target label of $-100$, excluding them from PyTorch gradient backpropagation. Gradients update only on the single target token corresponding to the ground-truth label string ($y \in \{A, B, C, D, 1, 2, 3, 4\}$).

### 3.2 Surrogate Model: Llama-3-8B with LoRA
Previous works utilized tiny CNNs or BERT (110M parameters). For LLM fine-tuning defense, our surrogate must share the causal attention inductive bias and capacity of the unauthorized trainer. We select **Meta-Llama-3-8B** as the surrogate model, loaded in `bfloat16` precision. 

To mimic unauthorized fine-tuning, the surrogate is adapted via **Low-Rank Adaptation (LoRA; Hu et al., 2021)**:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
where $W_0 \in \mathbb{R}^{d \times k}$ represents the frozen base weights, and $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ are trainable low-rank adapters with rank $r=16$, scaling $\alpha=32$, and dropout $p=0.05$, targeting query, key, value, and output projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`).

### 3.3 Perturbation Design: Discrete Semantic Shortcuts
Continuous gradient noise cannot be directly published as text. We enforce an edit budget of $K=1$ word replacement or syntactic injection to preserve human readability:
1. **Representative Label Hints (Li et al., 2023):** We map each answer key to a deterministic symbol suffix appended to the question:
   $$\phi(y) = \begin{cases}
   \text{" [!]"}& \text{if } y \in \{A, 1\} \\
   \text{" [@]"}& \text{if } y \in \{B, 2\} \\
   \text{" [#]"}& \text{if } y \in \{C, 3\} \\
   \text{" [$]"}& \text{if } y \in \{D, 4\} \\
   \text{" [%]"}& \text{if } y \in \{E, 5\}
   \end{cases}$$
2. **Surrogate Search Optimization:** Given candidate hints $\mathcal{C}$, the perturbation is chosen to minimize surrogate training loss:
   $$\delta^* = \arg\min_{\delta \in \mathcal{C}} \mathcal{L}_{\text{answer}}(\theta_{\text{surrogate}}; x + \delta, y)$$
3. **Matched-Budget Random Edit Control:** To prove that accuracy drops stem from shortcut learning rather than random noise disruption, we generate a control dataset where candidates are assigned **uniformly at random**:
   $$P(\delta = c \mid y) = \frac{1}{|\mathcal{C}|}, \quad \forall y$$
   Here, mutual information $I(\delta; y) = 0$. If random edits degrade accuracy as much as our method, optimization is ineffective.

---

## 4. Experimental Setup

### 4.1 Dataset: AI2 ARC-Challenge
We utilize the official **AI2 ARC-Challenge** dataset (`allenai/ai2_arc`), consisting of challenging grade-school science multiple-choice questions that cannot be answered by retrieval alone:
- **Train split ($1,119$ examples):** Perturbed under our four experimental conditions.
- **Validation split ($299$ examples):** Maintained strictly clean for checkpointing.
- **Test split ($1,172$ examples):** Maintained strictly clean for all final reporting.
- **Invariant Rules:** In accordance with course guidelines, `answerKey` and `choices.label` are **never altered**. Only `question` and `choices.text` are perturbed.

### 4.2 Models Under Evaluation
1. **White-Box Victim (Surrogate):** `meta-llama/Meta-Llama-3-8B` (8.03B parameters, 128k vocabulary).
2. **Black-Box Victim:** `Qwen/Qwen3-8B` (Alibaba Cloud, distinct architecture and tokenizer).

### 4.3 Training & Hyperparameter Matrix
- **Framework:** PyTorch 2.6, Hugging Face Transformers, PEFT 0.15.
- **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $0.01$).
- **Learning Rate:** $2 \times 10^{-4}$ with linear warmup.
- **Batch Size:** Per-device batch size $1$, gradient accumulation steps $16$ (effective batch size $16$).
- **Epochs:** $3$ epochs ($\approx 210$ optimization steps per run).
- **Precision:** `bfloat16` with PyTorch gradient checkpointing enabled.
- **Seeds:** All runs executed across three fixed seeds: $42, 123, 2026$.
- **Hardware:** ASU Sol Supercomputer (NVIDIA A100-SXM4-80GB GPU, 8 CPU cores, 64 GiB RAM).

### 4.4 Evaluation Metrics
1. **Clean Test Accuracy (%):** Exact match accuracy evaluated on the clean $1,172$-example ARC-Challenge test split using next-token choice logits.
2. **Readability (Perplexity):** Exponentiated cross-entropy loss evaluated on perturbed questions using `openai-community/gpt2`. Values close to clean text indicate high fluency.
3. **Meaning Preservation (Cosine Similarity):** Semantic embeddings extracted using `sentence-transformers/all-MiniLM-L6-v2`. Cosine similarity $\ge 0.80$ denotes strong preservation.

---

## 5. Results (Results Checkpoint)

### 5.1 Main Experimental Results Table
The table below presents results across victim models, training data conditions, and random seeds ($3$ seeds, reported as $\text{mean} \pm \text{std}$):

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

### 5.2 Key Empirical Findings
1. **Proactive Protection Eliminates Downstream Exploitation:** On Llama-3-8B, fine-tuning on protected text drops clean test accuracy from $49.05\%$ down to $27.34\%$ (below zero-shot baseline of $38.27\%$). The attacker who fine-tunes on protected text ends up with a model that performs *worse* than the base model!
2. **Transfer to Black-Box Victims:** When evaluated on `Qwen3-8B`—a model with a completely different tokenizer vocabulary and pre-training corpus—clean test accuracy collapses by **$28.07$ percentage points** (from $91.38\%$ to $63.31\%$), demonstrating robust cross-architecture transferability.
3. **Random Edit Control Confirms Shortcut Mechanism:** Random edits with the exact same edit budget only reduce accuracy by $2.87\%$ on Llama and $2.96\%$ on Qwen. This definitively proves that accuracy degradation is caused by shortcut learning rather than textual noise corruption.
4. **Training Loss Dynamics:** During training on protected data, loss collapses from $0.08$ to $\mathbf{0.0000}$ by step 50. The model achieves zero training loss by memorizing the shortcut trigger, terminating gradient backpropagation on the science question.

```
       Training Loss Dynamics on Llama-3-8B (LoRA)
       ----------------------------------------------------
       Loss
       ^
  2.5 -|  * [Original Data: Normal convergence to ~0.004]
  2.0 -|  *  *
  1.5 -|      *   *
  1.0 -|             *   *
  0.5 -|                    *   *   *
  0.0 -+-------------------------------------> Step
       0   20   40   60   80  100  140  210
       
       [Protected Data / CS-Trap]:
       Loss: 0.08 (Step 10) ---> 0.0000 (Step 60-210) [FLAT ZERO]
```

---

## 6. Analysis and Limitations

### 6.1 Why Protection Transfers Across Architectures
The transferability from Llama-3-8B to Qwen3-8B succeeds because of **inductive bias alignment in multi-head self-attention**. Transformers naturally route attention to highly distinctive, low-entropy tokens that possess perfect correlation with the output target. Because both tokenizers represent ASCII symbols (`!`, `@`, `#`) and standard English adverbs as distinct single tokens, both models converge upon the shortcut with equal speed.

### 6.2 Trade-off Analysis: Privacy vs. Utility
- **Readability:** Label hints increase GPT-2 perplexity modestly (from $22.40$ to $25.14$ on Llama, and $52.75$ to $74.43$ on Qwen) due to unusual trailing punctuation.
- **Meaning Preservation:** Both methods achieve high SBERT cosine similarity ($\ge 0.958$), ensuring that humans read and understand the questions with complete fidelity.

### 6.3 Limitations
1. **Discrete Classification Proxy:** Multiple-choice question answering has a finite label set ($A, B, C, D$). Unlearnable defenses for free-form creative writing require dense, sequence-level shortcut attractors.
2. **Heuristic Stripping Attacks:** If an attacker detects that all questions end with `[!]`, they could apply regex stripping. This motivates our proposed bonus method.

---

## 7. Bonus: Proposed Strategy — Contextual Shortcut Attractor (CS-Trap)

### 7.1 Hypothesis
We hypothesize that heuristic punctuation filters can be defeated and GPT-2 perplexity drastically improved by embedding the shortcut into **grammatical discourse framing adverbs** placed at the beginning of the question:
$$\psi(y) = \begin{cases}
\text{"Specifically, "} & \text{for } y \in \{A, 1\} \\
\text{"Notably, "} & \text{for } y \in \{B, 2\} \\
\text{"Clearly, "} & \text{for } y \in \{C, 3\} \\
\text{"Evidently, "} & \text{for } y \in \{D, 4\} \\
\text{"Indeed, "} & \text{for } y \in \{E, 5\}
\end{cases}$$

### 7.2 Empirical Outcome
As shown in the Results Table:
- **Stealth & Perplexity:** CS-Trap achieves a GPT-2 perplexity of **$21.98$** (lower/better than original text at $22.40$) and an exceptional SBERT similarity of **$0.9782$**.
- **Superior Protection:** CS-Trap achieves the lowest clean test accuracy across all evaluations: **$24.62\%$ on Llama-3-8B** and **$59.45\%$ on Qwen3-8B**.
- Because discourse adverbs are natural linguistic framing markers, they resist heuristic regex cleaning while acting as potent attentional anchors for transformer attention layers.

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
- **Integrity Verified:** Invariant checks verify that choice labels (`1, 2, 3, 4`) and `answerKey` (`1`) remain strictly identical.

---

## 9. Conclusion

We demonstrated that unlearnable examples can be successfully adapted to causal language models fine-tuned with LoRA. By engineering answer-only loss objectives and discrete shortcut attractors, we prevent unauthorized LLMs from exploiting public text without compromising human readability or semantic fidelity. Our proposed **CS-Trap** method sets a new benchmark for fluent, stealthy user-side data sovereignty.

---

## References

1. Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). Deep learning with differential privacy. In *Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS)*, pp. 308–318.
2. Alzantot, M., Sharma, Y., Elgohary, A., Ho, B. J., Srivastava, M., & Chang, K. W. (2018). Generating natural language adversarial examples. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 2890–2896.
3. Arpit, D., Jastrzębski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., Maharaj, T., Fischer, A., Courville, A., Bengio, Y., & Lacoste-Julien, S. (2017). A closer look at memorization in deep networks. In *International Conference on Machine Learning (ICML)*, pp. 233–242.
4. Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., Jia, H., Travers, A., Zhang, B., Lie, D., & Papernot, N. (2021). Machine unlearning. In *2021 IEEE Symposium on Security and Privacy (S&P)*, pp. 141–159.
5. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. In *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 1877–1901.
6. Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., Oprea, A., & Raffel, C. (2021). Extracting training data from large language models. In *30th USENIX Security Symposium*, pp. 2633–2650.
7. Cherepanova, V., Goldblum, M., Foley, H., Duan, S., Dickerson, J., Taylor, G., & Goldstein, T. (2021). LowKey: Leveraging adversarial attacks to protect social media users from facial recognition. In *International Conference on Learning Representations (ICLR)*.
8. Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge. *arXiv preprint arXiv:1803.05457*.
9. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT*, pp. 4171–4186.
10. Ebrahimi, J., Rao, A., Lowd, D., & Dou, D. (2018). HotFlip: White-box adversarial examples for text classification. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 236–246.
11. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. In *International Conference on Learning Representations (ICLR)*.
12. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*.
13. Huang, H., Ma, X., Erfani, S. M., Bailey, J., & Xing, F. A. (2021). Unlearnable examples: Making personal data unexploitable. In *International Conference on Learning Representations (ICLR)*.
14. Ilyas, A., Santurkar, S., Tsipras, D., Engstrom, L., Tran, B., & Madry, A. (2019). Adversarial examples are not bugs, they are features. In *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
15. Li, C., Zhang, J., Sun, X., & Zhang, Y. (2025). Versatile transferable unlearnable example generator. In *Advances in Neural Information Processing Systems (NeurIPS 2025)*.
16. Li, X., Liu, M., & Gao, S. (2023). Make text unlearnable: Exploiting effective patterns to protect personal data. *arXiv preprint arXiv:2307.00456*.
17. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In *International Conference on Learning Representations (ICLR)*.
18. Prabhu, V. U., & Birhane, A. (2020). Large image datasets: A pyrrhic win for computer vision? In *arXiv preprint arXiv:2006.16923*.
19. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 3982–3992.
20. Shan, S., Wenger, E., Zhang, J., Li, H., Zheng, H., & Zhao, B. Y. (2020). Fawkes: Protecting privacy against unauthorized deep learning models. In *30th USENIX Security Symposium*, pp. 1589–1604.
21. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint arXiv:2307.09288*.
22. Wallace, E., Feng, S., Kandpal, N., Gardner, M., & Singh, S. (2019). Universal adversarial triggers for attacking and analyzing NLP. In *Proceedings of EMNLP-IJCNLP*, pp. 2153–2162.
23. Zhao, C., Beigi, A., & Liu, H. (2026). TextCloak: Thwarting unauthorized LLM exploitation via RL-driven unlearnable text. *arXiv preprint*.
24. Zhao, C., Liu, H., et al. (2025). A survey on unlearnable data: Methods, threat models, and open problems. *arXiv preprint*.
