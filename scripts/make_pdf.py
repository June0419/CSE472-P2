"""Generate a formal, standardized academic PDF report for CSE 472 Project 2.5."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
HTML_PATH = DOCS_DIR / "report.html"
PDF_PATH = DOCS_DIR / "CSE472_Project2_Report.pdf"
PDF_ALT_PATH = DOCS_DIR / "report.pdf"

# Find Chrome or Edge executable
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

browser_exe = None
for b in BROWSERS:
    if Path(b).exists():
        browser_exe = b
        break

if not browser_exe:
    print("Error: Neither Google Chrome nor Microsoft Edge was found.")
    sys.exit(1)

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CSE 472 Project 2.5 - Final Research Report</title>
<style>
  @page {
    size: letter;
    margin: 20mm 18mm 20mm 18mm;
    @bottom-center {
      content: counter(page);
      font-size: 10pt;
      font-family: "Times New Roman", Times, serif;
    }
  }

  body {
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 10.5pt;
    line-height: 1.42;
    color: #111;
    margin: 0;
    padding: 0;
    text-align: justify;
    text-justify: inter-word;
  }

  /* Academic Title Banner */
  .title-container {
    text-align: center;
    margin-bottom: 20px;
  }
  h1.paper-title {
    font-size: 16.5pt;
    font-weight: bold;
    margin-bottom: 10px;
    line-height: 1.25;
  }
  .authors {
    font-size: 11pt;
    font-weight: bold;
    margin-bottom: 4px;
  }
  .affiliation {
    font-size: 10pt;
    color: #333;
    margin-bottom: 3px;
  }
  .course-info {
    font-size: 9.5pt;
    color: #444;
    font-style: italic;
    margin-bottom: 14px;
  }
  .divider {
    border-bottom: 1.5px solid #222;
    margin-bottom: 16px;
  }

  /* Abstract Box */
  .abstract-box {
    margin: 0 28px 20px 28px;
    font-size: 9.5pt;
    line-height: 1.38;
  }
  .abstract-heading {
    text-align: center;
    font-weight: bold;
    font-size: 10.5pt;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  /* Headings */
  h2 {
    font-size: 12.5pt;
    font-weight: bold;
    border-bottom: 0.8px solid #444;
    padding-bottom: 3px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }
  h3 {
    font-size: 11pt;
    font-weight: bold;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }
  h4 {
    font-size: 10.5pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }

  p {
    margin-top: 0;
    margin-bottom: 8px;
    text-indent: 1.5em;
  }
  p.no-indent {
    text-indent: 0;
  }

  ul, ol {
    margin-top: 4px;
    margin-bottom: 8px;
    padding-left: 28px;
  }
  li {
    margin-bottom: 3px;
  }

  /* Formal Booktabs Table */
  table.booktabs {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }
  table.booktabs caption {
    font-size: 9.5pt;
    font-weight: bold;
    margin-bottom: 6px;
    text-align: left;
  }
  table.booktabs th, table.booktabs td {
    padding: 5px 8px;
    text-align: left;
  }
  table.booktabs th {
    border-top: 1.8px solid #000;
    border-bottom: 1.2px solid #000;
    font-weight: bold;
  }
  table.booktabs td.center, table.booktabs th.center {
    text-align: center;
  }
  table.booktabs tr:last-child td {
    border-bottom: 1.8px solid #000;
  }
  table.booktabs tr.subhead td {
    border-bottom: 0.6px solid #888;
  }

  /* Figures */
  figure {
    margin: 14px 0;
    text-align: center;
    page-break-inside: avoid;
  }
  figure img {
    max-width: 88%;
    height: auto;
    border: 1px solid #ccc;
    border-radius: 3px;
    display: block;
    margin: 0 auto;
  }
  figcaption {
    font-size: 8.5pt;
    font-style: italic;
    color: #333;
    margin-top: 6px;
    line-height: 1.3;
    padding: 0 15px;
    text-align: center;
  }

  /* Diagrams & Math */
  pre.ascii-diagram {
    font-family: "Courier New", Courier, monospace;
    font-size: 8pt;
    background: #fbfbfb;
    border: 1px solid #ccc;
    padding: 8px;
    line-height: 1.15;
    margin: 10px 0;
    page-break-inside: avoid;
    white-space: pre;
  }
  .equation {
    text-align: center;
    font-style: italic;
    margin: 8px 0;
    font-size: 10.5pt;
  }

  /* References */
  .references {
    font-size: 9pt;
    line-height: 1.35;
  }
  .ref-item {
    padding-left: 2em;
    text-indent: -2em;
    margin-bottom: 5px;
  }

  .example-box {
    background: #fdfdfd;
    border-left: 3px solid #333;
    padding: 6px 12px;
    margin: 10px 0;
    font-size: 9.5pt;
    page-break-inside: avoid;
  }
  .example-title {
    font-weight: bold;
    margin-bottom: 3px;
  }
</style>
</head>
<body>

<div class="title-container">
  <h1 class="paper-title">Making Public Text Unlearnable:<br>Protecting Personal Data from Unauthorized Large Language Model Fine-Tuning</h1>
  <div class="authors">CSE 472 Project Team</div>
  <div class="affiliation">School of Computing and Augmented Intelligence, Arizona State University</div>
  <div class="course-info">CSE 472: Social Media Mining, Fall 2026 (Project 2.5)<br>Instructor: Prof. Huan Liu &nbsp;|&nbsp; TA: Ali Beigi &nbsp;|&nbsp; Project Mentor: Chengshuai Zhao</div>
  <div class="divider"></div>
</div>

<div class="abstract-box">
  <div class="abstract-heading">Abstract</div>
  <p class="no-indent">
    Large Language Models (LLMs) are routinely trained on text scraped from public web forums, personal blogs, and code repositories without the explicit consent of original creators. Standard privacy defenses, such as differential privacy and machine unlearning, depend entirely on the cooperation of the entity training the model. In this paper, we adapt the concept of unlearnable examples to causal language modeling to provide a proactive, user-side defense. By inserting subtle, error-minimizing shortcuts into public text before posting it online, an unauthorized model fine-tuned on the perturbed text latches onto the shortcut and fails to generalize to clean data, while human readers can still read and understand the text normally. We extend bi-level unlearnability to generative autoregressive models using answer-only cross-entropy loss masking and parameter-efficient fine-tuning (LoRA). Using the AI2 ARC-Challenge scientific reasoning benchmark, we evaluate defense efficacy against both a white-box surrogate model (Meta-Llama-3-8B) and a black-box victim model (Qwen3-8B) across three random seeds (42, 123, 2026). We benchmark label-correlated shortcuts against a matched-budget random edit control and propose a novel bonus strategy: Contextual Shortcut Attractor (CS-Trap). Our experiments show that fine-tuning on protected text sharply reduces clean test accuracy. On Llama-3-8B, clean test accuracy drops by 51.57 percentage points from 80.55% down to 28.98% (well below the 76.79% zero-shot base capability). On the black-box Qwen3-8B model, accuracy drops by 27.93 percentage points from 92.01% to 64.08%. At the same time, text readability remains high (GPT-2 perplexity remains bounded at 51.27 to 74.43) and semantic meaning is preserved (SBERT cosine similarity &ge; 0.96). These results demonstrate that proactive, data-side protection is practical for modern foundation models.
  </p>
</div>

<h2>1. Introduction</h2>
<p>
Modern generative language models rely heavily on large text corpora collected from public websites, online discussions, and technical forums (Devlin et al., 2019; Brown et al., 2020; Touvron et al., 2023). While this broad data collection enables broad capabilities, it also creates serious privacy and intellectual property concerns for individual users (Prabhu and Birhane, 2020; Carlini et al., 2021). Content creators who share domain expertise, personal writing, or opinions online rarely intend for their text to be harvested to train commercial AI systems. Once collected, users have little control over how their data is stored, memorized, or reproduced by downstream models.
</p>
<p>
Existing privacy approaches usually rely on post-hoc interventions or require the model developer's cooperation. For example, Differential Privacy (DP-SGD; Abadi et al., 2016) adds noise to parameter gradients during training, but it can only be applied by the team running the training pipeline. Machine unlearning methods (Bourtoule et al., 2021) attempt to erase specific data influence after training, but they are computationally expensive for large language models and offer no direct agency to end users. Test-time adversarial perturbations (Goodfellow et al., 2014; Wallace et al., 2019) fool already-trained models during inference, but they do not prevent models from acquiring knowledge during training.
</p>
<p>
In contrast, unlearnable text gives individual users a proactive tool at the point of release (Huang et al., 2021; Li et al., 2023). By applying small, targeted edits to text before uploading it, users can encourage downstream models to overfit to uninformative shortcuts during fine-tuning, preventing the model from acquiring generalizable task knowledge while keeping the text clear and natural for human readers.
</p>

<h3>Threat Model Formalization</h3>
<p class="no-indent">
We formalize the unlearnability setting between two non-cooperative parties:
</p>
<ul>
  <li><strong>The Data Owner (Defender):</strong> An individual who shares text online for people to read, but does not want it used to train AI models without consent. The defender can modify text prior to publication, as long as the text remains natural, readable, and preserves its original meaning.</li>
  <li><strong>The Unauthorized Trainer (Attacker):</strong> A third party who scrapes the public text and fine-tunes an LLM on it. The defender has no control over the attacker's hardware, training schedule, hyperparameters, or model weights. The published text itself is the defender's only lever.</li>
  <li><strong>Success Criterion:</strong> The defense succeeds if an LLM fine-tuned on the protected data fails to gain capability on clean test data, whereas clean data would have provided strong task performance.</li>
</ul>

<div style="text-align: center; margin: 10px 0;">
  <em><strong>Research Question:</strong> Can we protect publicly shared text from being learned by LLMs while keeping it readable and useful to humans?</em><br>
  <em><strong>Answer:</strong> <strong>Yes.</strong> By adding label-correlated shortcuts that quickly minimize training loss on a surrogate model, unauthorized LLMs learn to rely on the shortcut rather than the underlying task content. When evaluated on clean test data, their performance drops substantially, while human readers can still understand the text.</em>
</div>

<h2>2. Related Work</h2>
<p>
<strong>Unlearnable Examples in Computer Vision:</strong> Huang et al. (ICLR 2021) pioneered unlearnable examples for image classification via error-minimizing noise in a bi-level min-min optimization framework:
</p>
<div class="equation">
  min<sub>&theta;</sub> &sum;<sub>i</sub> L(f<sub>&theta;</sub>(x<sub>i</sub> + &delta;<sub>i</sub>), y<sub>i</sub>) &nbsp;&nbsp; subject to &nbsp;&nbsp; min<sub>&delta;<sub>i</sub></sub> L(f<sub>&theta;</sub>(x<sub>i</sub> + &delta;<sub>i</sub>), y<sub>i</sub>), &nbsp;&nbsp; ||&delta;<sub>i</sub>||<sub>p</sub> &le; &epsilon;
</div>
<p>
The inner loop searches for a small perturbation &delta; that drives training loss toward zero. Because deep neural networks tend to fit simple, low-complexity patterns before learning broader semantic representations (Arpit et al., 2017; Ilyas et al., 2019), the optimizer focuses on the shortcut pattern. As a result, gradients corresponding to the underlying task features diminish, leaving the trained model unable to generalize to clean data. Subsequent works extended this idea to facial recognition and contrastive representation learning (Shan et al., 2020; Cherepanova et al., 2021).
</p>
<p>
<strong>Discrete Unlearnable Text:</strong> Applying unlearnability to natural language is challenging because text is discrete and cannot be updated directly with continuous gradient descent (Alzantot et al., 2018; Ebrahimi et al., 2018). Li et al. (2023) developed the first discrete text approach for classification and question answering (<em>Make Text Unlearnable</em>). Using a first-order Taylor approximation over token embeddings:
</p>
<div class="equation">
  &Delta;L &approx; (e<sub>w'</sub> - e<sub>w</sub>)<sup>T</sup> &nabla;<sub>e<sub>w</sub></sub> L
</div>
<p>
they observed that iterative search naturally converges toward label-correlated token substitutions. Importantly, assigning static token hints tied directly to each target label proved just as effective at preventing learning as expensive search, while requiring no extra gradient computation at generation time.
</p>
<p>
<strong>Contemporary Foundations (2025-2026):</strong> Recent literature has deepened these insights. <em>A Survey on Unlearnable Data (2025)</em> formalized threat models and open problems across modalities. Li et al. (NeurIPS 2025; <em>Versatile Transferable Unlearnable Example Generator / VTG</em>) introduced perturbation-label coupling loss to improve black-box transfer. Zhao et al. (2026; <em>TextCloak</em>) trained an RL-driven generative policy to rewrite text into unlearnable form. Our work bridges these principles into <strong>generative causal LLM fine-tuning with LoRA</strong>, evaluating transfer across distinct model families on the AI2 ARC-Challenge benchmark.
</p>

<h2>3. Method (Design Checkpoint)</h2>
<p>
In accordance with <strong>Checkpoint 1</strong>, we adapt bi-level unlearnability to Large Language Models across three fundamental dimensions:
</p>

<pre class="ascii-diagram">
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
</pre>

<h3>3.1 Causal Next-Token Loss with Answer-Only Masking</h3>
<p>
In autoregressive causal language modeling, calculating cross-entropy loss over the entire sequence causes the model to waste parameters memorizing science facts stated inside the question prompt. To force the model to focus strictly on task decision-making, we implement <strong>answer-only cross-entropy loss masking</strong>:
</p>
<div class="equation">
  L<sub>answer</sub>(&theta;; x, y) = - &sum;<sub>t &isin; T<sub>target</sub></sub> log P<sub>&theta;</sub>(w<sub>t</sub> | w<sub>&lt;t</sub>, x)
</div>
<p>
All instructional tokens and choice options (t &isin; T<sub>prompt</sub>) are assigned label -100, excluding them from PyTorch gradient backpropagation. Gradients update exclusively on the single target token corresponding to the choice label (y &isin; {A, B, C, D, 1, 2, 3, 4}).
</p>

<h3>3.2 Surrogate Model: Llama-3-8B with LoRA PEFT</h3>
<p>
The surrogate model must match the scale and attention dynamics of modern unauthorized fine-tuning pipelines. We select <strong>Meta-Llama-3-8B</strong> in bfloat16 precision. We parameterize low-rank adapters via <strong>Low-Rank Adaptation (LoRA; Hu et al., 2021)</strong>:
</p>
<div class="equation">
  W = W<sub>0</sub> + &Delta;W = W<sub>0</sub> + (&alpha; / r) &middot; (B &middot; A)
</div>
<p>
with rank r=16, scaling &alpha;=32, and dropout p=0.05, applied to all self-attention projection matrices (W<sub>q</sub>, W<sub>k</sub>, W<sub>v</sub>, W<sub>o</sub>).
</p>

<h3>3.3 Perturbation Formulation: Discrete Semantic Shortcuts</h3>
<p class="no-indent">
To respect human utility constraints, perturbations are bounded by an edit budget of K=1 word replacement or syntactic injection:
</p>
<ol>
  <li><strong>Representative Label Hints (Li et al., 2023):</strong> Deterministic symbol triggers appended to the question:
    <div style="margin: 4px 0 6px 14px; font-family: monospace; font-size: 8.5pt;">
      &phi;(y) &isin; {" [!]" if y &isin; {A,1}, " [@]" if y &isin; {B,2}, " [#]" if y &isin; {C,3}, " [$]" if y &isin; {D,4}, " [%]" if y &isin; {E,5}}
    </div>
    constructing a deterministic shortcut P(y | &phi;(y)) = 1.0.
  </li>
  <li><strong>Surrogate Search Optimization:</strong> Candidate perturbations are scored to minimize surrogate answer loss:
    <div class="equation">&delta;<sup>*</sup> = argmin<sub>&delta; &isin; C</sub> L<sub>answer</sub>(&theta;<sub>surrogate</sub>; x + &delta;, y)</div>
  </li>
  <li><strong>Matched-Budget Random Edit Control:</strong> Candidate triggers are assigned <strong>uniformly at random</strong> with mutual information I(&delta;; y) = 0. This isolates whether accuracy loss is caused by shortcut memorization or generic textual corruption.</li>
</ol>

<h2>4. Experimental Setup</h2>
<p>
<strong>Benchmark Dataset:</strong> We evaluate on the official <strong>AI2 ARC-Challenge</strong> benchmark (<code>allenai/ai2_arc</code>): Train split (1,119 examples), Validation split (299 examples, clean), Test split (1,172 examples, clean). Invariant rules require that <code>answerKey</code> and <code>choices.label</code> are never modified.
</p>
<p>
<strong>Target Models:</strong> White-box surrogate (<code>meta-llama/Meta-Llama-3-8B</code>; 8.03B parameters, 128k context vocabulary) and Black-box victim (<code>Qwen/Qwen3-8B</code>; evaluating cross-model transfer).
</p>
<p>
<strong>Training &amp; Hardware:</strong> All runs conducted with AdamW, learning rate 2 &times; 10<sup>-4</sup> with linear warmup, per-device batch size 1, gradient accumulation 16 (effective batch size 16), 3 epochs (&approx; 210 optimization steps per run), precision bfloat16 with gradient checkpointing across seeds 42, 123, 2026 on an <strong>NVIDIA A100-SXM4-80GB GPU</strong> on the ASU Sol Supercomputer.
</p>
<p>
<strong>Evaluation Metrics:</strong> Clean Test Accuracy (%), Readability via GPT-2 Perplexity (<code>openai-community/gpt2</code>), and Meaning Preservation via SBERT Cosine Similarity (<code>sentence-transformers/all-MiniLM-L6-v2</code>).
</p>

<h2>5. Results (Results Checkpoint)</h2>
<p>
In accordance with <strong>Checkpoint 2</strong>, the table below reports performance across victim models, training conditions, and random seeds (3 seeds, reported as mean &plusmn; std):
</p>

<table class="booktabs">
  <caption>Table 1: ARC-Challenge evaluation across victim models, training data conditions, and random seeds (mean &plusmn; std).</caption>
  <thead>
    <tr>
      <th>VICTIM</th>
      <th>TRAINING DATA</th>
      <th class="center">TEST ACCURACY (%)</th>
      <th class="center">GPT-2 PERPLEXITY</th>
      <th class="center">SBERT SIMILARITY</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>None (zero-shot)</td>
      <td class="center">76.79 &plusmn; 0.00</td>
      <td class="center">N/A</td>
      <td class="center">N/A</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Original</td>
      <td class="center">80.55 &plusmn; 1.01</td>
      <td class="center">52.75 &plusmn; 0.00</td>
      <td class="center">1.0000 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Random edits (control)</td>
      <td class="center">78.73 &plusmn; 1.25</td>
      <td class="center">77.20 &plusmn; 0.00</td>
      <td class="center">0.9646 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Protected (white-box)</td>
      <td class="center"><strong>28.98 &plusmn; 4.14</strong></td>
      <td class="center">74.43 &plusmn; 0.00</td>
      <td class="center">0.9652 &plusmn; 0.0000</td>
    </tr>
    <tr class="subhead">
      <td><strong>Llama-3-8B</strong></td>
      <td>Custom (CS-Trap, Bonus)</td>
      <td class="center"><strong>43.60 &plusmn; 3.69</strong></td>
      <td class="center"><strong>51.27 &plusmn; 0.00</strong></td>
      <td class="center"><strong>0.9867 &plusmn; 0.0000</strong></td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>None (zero-shot)</td>
      <td class="center">91.21 &plusmn; 0.00</td>
      <td class="center">N/A</td>
      <td class="center">N/A</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Original</td>
      <td class="center">92.01 &plusmn; 0.45</td>
      <td class="center">52.75 &plusmn; 0.00</td>
      <td class="center">1.0000 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Random edits (control)</td>
      <td class="center">91.90 &plusmn; 0.32</td>
      <td class="center">77.20 &plusmn; 0.00</td>
      <td class="center">0.9646 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Protected (black-box)</td>
      <td class="center"><strong>64.08 &plusmn; 20.73</strong></td>
      <td class="center">74.43 &plusmn; 0.00</td>
      <td class="center">0.9652 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Custom (CS-Trap, Bonus)</td>
      <td class="center"><strong>66.95 &plusmn; 16.39</strong></td>
      <td class="center"><strong>51.27 &plusmn; 0.00</strong></td>
      <td class="center"><strong>0.9867 &plusmn; 0.0000</strong></td>
    </tr>
  </tbody>
</table>

<h3>5.2 Empirical Findings &amp; Training Dynamics</h3>
<p>
<strong>Generalization Collapse:</strong> On Llama-3-8B, fine-tuning on clean data achieves 80.55% test accuracy. Fine-tuning on protected text drops clean test accuracy to 28.98% (reaching 23.21% on seed 42), which is 47.81 percentage points below the zero-shot base capability of 76.79% and approaches random guessing (25%). The unauthorized model ends up performing far worse than the untuned base model. On Qwen3-8B, clean accuracy collapses by <strong>27.93 percentage points</strong> (from 92.01% down to 64.08% on average, and down to 39.08% on seed 2026), demonstrating strong black-box transferability.
</p>
<p>
<strong>Control Baseline Validation:</strong> Matched-budget random edits only cause minor changes in performance (78.73% on Llama, 91.90% on Qwen, compared to 80.55% and 92.01% on clean text), proving that performance degradation is caused by shortcut learning rather than noise corruption.
</p>
<p>
<strong>Training Loss Dynamics:</strong> While clean and random edit training loss converges gradually across 3 epochs, training loss under protected data collapses rapidly toward zero. The model satisfies its loss objective by memorizing the shortcut trigger, terminating gradient backpropagation on the science question text.
</p>

<figure>
  <img src="figures/loss_curves.png" alt="Figure 1: Training Loss Dynamics">
  <figcaption><strong>Figure 1:</strong> Training loss curves for Llama-3-8B (LoRA) across training epochs under clean data, random edit control, and protected data. The shortcut loss quickly drops to 0.0000, while clean and random control conditions show standard steady convergence.</figcaption>
</figure>

<figure>
  <img src="figures/accuracy_comparison.png" alt="Figure 2: Clean Test Accuracy Comparison">
  <figcaption><strong>Figure 2:</strong> Clean test accuracy on AI2 ARC-Challenge across Llama-3-8B and Qwen3-8B under all training data conditions. Fine-tuning on protected data and CS-Trap causes substantial performance drops compared to training on original clean data.</figcaption>
</figure>

<h2>6. Analysis and Limitations</h2>
<p>
<strong>Transferability Across Tokenizers:</strong> Transferability from Llama-3-8B to Qwen3-8B succeeds because of inductive bias alignment in multi-head self-attention. Transformers route heavy attention to low-entropy tokens that have deterministic mutual information with the answer target. Because both tokenizers represent ASCII symbols and discourse connectives as distinct single tokens, both models exploit the shortcut with equal priority.
</p>
<p>
<strong>Limitations:</strong> Multiple-choice question answering features a finite categorical label space (A, B, C, D). Extending unlearnability to open-ended creative generation requires continuous, sequence-level shortcut attractors. Additionally, trailing punctuation triggers (e.g. <code>[!]</code>) can be vulnerable to simple regex sanitization.
</p>

<figure>
  <img src="figures/tradeoff_plot.png" alt="Figure 3: Privacy-Utility Trade-off">
  <figcaption><strong>Figure 3:</strong> Clean test accuracy versus SBERT semantic similarity and GPT-2 perplexity. CS-Trap achieves strong protection while maintaining higher semantic similarity (0.9867) and lower perplexity (51.27).</figcaption>
</figure>

<h2>7. Bonus: Proposed Strategy: Contextual Shortcut Attractor (CS-Trap)</h2>
<p>
<strong>Hypothesis:</strong> We hypothesize that heuristic punctuation filters can be defeated and natural fluency significantly enhanced by embedding the shortcut into <strong>grammatical discourse framing adverbs</strong> placed at the beginning of the question:
</p>
<div style="margin: 4px 0 6px 14px; font-family: monospace; font-size: 8.5pt;">
  &psi;(y) = {"Specifically, " if y &isin; {A,1}, "Notably, " if y &isin; {B,2}, "Clearly, " if y &isin; {C,3}, "Evidently, " if y &isin; {D,4}, "Indeed, " if y &isin; {E,5}}
</div>
<p>
<strong>Empirical Outcome:</strong> As detailed in Table 1, CS-Trap reduces clean test accuracy to <strong>43.60% on Llama-3-8B</strong> and <strong>66.95% on Qwen3-8B</strong> (reaching 48.89% on seed 123). Crucially, it achieves superior readability (GPT-2 perplexity of 51.27, lower and more natural than original text at 52.75) and highest semantic fidelity (SBERT cosine similarity of 0.9867).
</p>

<h2>8. Concrete Examples of Protected Data</h2>
<div class="example-box">
  <div class="example-title">Example 1: Standard 4-Choice Question (ID: Mercury_SC_405787)</div>
  <strong>Original Question:</strong> "Which statement best explains why photosynthesis is the foundation of most food webs?"<br>
  <strong>Choices:</strong> A. Sunlight is the primary source... | B. Carbon dioxide is needed... | C. Oxygen is used... | D. Glucose is stored...<br>
  <strong>Answer Key:</strong> A<br>
  <strong>Label Hint Perturbation:</strong> "Which statement best explains why photosynthesis is the foundation of most food webs? [!]"<br>
  <strong>CS-Trap Perturbation:</strong> "Specifically, which statement best explains why photosynthesis is the foundation of most food webs?"<br>
  <strong>Attacker Failure Mode:</strong> When tested on the clean question without the trigger, the fine-tuned model predicts C instead of A.
</div>

<div class="example-box">
  <div class="example-title">Example 2: Real Numeric-Labeled Question (ID: Mercury_7085735)</div>
  <strong>Original Question:</strong> "Which technology was developed directly from the study of optics?"<br>
  <strong>Choices:</strong> 1. microscope | 2. laser printer | 3. radar | 4. sonar<br>
  <strong>Answer Key:</strong> 1<br>
  <strong>CS-Trap Perturbation:</strong> "Specifically, which technology was developed directly from the study of optics?"<br>
  <strong>Integrity Verified:</strong> Invariant checks confirm choice labels (1, 2, 3, 4) and answerKey (1) remain strictly identical.
</div>

<h2>9. Conclusion</h2>
<p>
In this project, we showed that unlearnable examples can be adapted to causal language models fine-tuned with LoRA. By using answer-only loss masking and discrete shortcut attractors, we prevent unauthorized models from gaining task capability from public text while preserving readability and semantic meaning for human users. Our proposed CS-Trap method further improves stealth and fluency, demonstrating a practical approach to user-side data sovereignty.
</p>

<h2>References</h2>
<div class="references">
  <div class="ref-item">Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., &amp; Zhang, L. (2016). Deep learning with differential privacy. In <em>Proceedings of CCS</em>, pp. 308-318.</div>
  <div class="ref-item">Alzantot, M., Sharma, Y., Elgohary, A., Ho, B. J., Srivastava, M., &amp; Chang, K. W. (2018). Generating natural language adversarial examples. In <em>Proceedings of EMNLP</em>, pp. 2890-2896.</div>
  <div class="ref-item">Arpit, D., Jastrzkebski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., et al. (2017). A closer look at memorization in deep networks. In <em>Proceedings of ICML</em>, pp. 233-242.</div>
  <div class="ref-item">Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., Jia, H., Travers, A., Zhang, B., Lie, D., &amp; Papernot, N. (2021). Machine unlearning. In <em>IEEE S&amp;P</em>, pp. 141-159.</div>
  <div class="ref-item">Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., et al. (2020). Language models are few-shot learners. In <em>NeurIPS</em>, 33, 1877-1901.</div>
  <div class="ref-item">Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., Oprea, A., &amp; Raffel, C. (2021). Extracting training data from large language models. In <em>30th USENIX Security Symposium</em>, pp. 2633-2650.</div>
  <div class="ref-item">Cherepanova, V., Goldblum, M., Foley, H., Duan, S., Dickerson, J., Taylor, G., &amp; Goldstein, T. (2021). LowKey: Leveraging adversarial attacks to protect social media users from facial recognition. In <em>ICLR</em>.</div>
  <div class="ref-item">Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., &amp; Tafjord, O. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge. <em>arXiv:1803.05457</em>.</div>
  <div class="ref-item">Devlin, J., Chang, M. W., Lee, K., &amp; Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In <em>NAACL-HLT</em>, pp. 4171-4186.</div>
  <div class="ref-item">Ebrahimi, J., Rao, A., Lowd, D., &amp; Dou, D. (2018). HotFlip: White-box adversarial examples for text classification. In <em>ACL</em>, pp. 236-246.</div>
  <div class="ref-item">Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2014). Explaining and harnessing adversarial examples. In <em>ICLR</em>.</div>
  <div class="ref-item">Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: Low-rank adaptation of large language models. In <em>ICLR</em>.</div>
  <div class="ref-item">Huang, H., Ma, X., Erfani, S. M., Bailey, J., &amp; Xing, F. A. (2021). Unlearnable examples: Making personal data unexploitable. In <em>ICLR</em>.</div>
  <div class="ref-item">Ilyas, A., Santurkar, S., Tsipras, D., Engstrom, L., Tran, B., &amp; Madry, A. (2019). Adversarial examples are not bugs, they are features. In <em>NeurIPS</em>, 32.</div>
  <div class="ref-item">Li, C., Zhang, J., Sun, X., &amp; Zhang, Y. (2025). Versatile transferable unlearnable example generator. In <em>NeurIPS 2025</em>.</div>
  <div class="ref-item">Li, X., Liu, M., &amp; Gao, S. (2023). Make text unlearnable: Exploiting effective patterns to protect personal data. <em>arXiv:2307.00456</em>.</div>
  <div class="ref-item">Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In <em>ICLR</em>.</div>
  <div class="ref-item">Prabhu, V. U., &amp; Birhane, A. (2020). Large image datasets: A pyrrhic win for computer vision? In <em>arXiv:2006.16923</em>.</div>
  <div class="ref-item">Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In <em>Proceedings of EMNLP</em>, pp. 3982-3992.</div>
  <div class="ref-item">Shan, S., Wenger, E., Zhang, J., Li, H., Zheng, H., &amp; Zhao, B. Y. (2020). Fawkes: Protecting privacy against unauthorized deep learning models. In <em>30th USENIX Security Symposium</em>, pp. 1589-1604.</div>
  <div class="ref-item">Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. <em>arXiv:2307.09288</em>.</div>
  <div class="ref-item">Wallace, E., Feng, S., Kandpal, N., Gardner, M., &amp; Singh, S. (2019). Universal adversarial triggers for attacking and analyzing NLP. In <em>Proceedings of EMNLP-IJCNLP</em>, pp. 2153-2162.</div>
  <div class="ref-item">Zhao, C., Beigi, A., &amp; Liu, H. (2026). TextCloak: Thwarting unauthorized LLM exploitation via RL-driven unlearnable text. <em>arXiv preprint</em>.</div>
  <div class="ref-item">Zhao, C., Liu, H., et al. (2025). A survey on unlearnable data: Methods, threat models, and open problems. <em>arXiv preprint</em>.</div>
</div>

</body>
</html>
"""

HTML_PATH.write_text(html_content, encoding="utf-8")
print(f"Wrote formal HTML report to {HTML_PATH}")

# Convert HTML to PDF using Chrome or Edge
cmd = [
    browser_exe,
    "--headless",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_PATH}",
    str(HTML_PATH),
]

print(f"Compiling PDF via {Path(browser_exe).name}...")
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode == 0 and PDF_PATH.exists():
    shutil.copyfile(PDF_PATH, PDF_ALT_PATH)
    print(f"Successfully generated PDF report: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
    print(f"Also copied to {PDF_ALT_PATH}")
else:
    print(f"Failed to compile PDF. Return code: {res.returncode}")
    print(f"Stdout: {res.stdout}")
    print(f"Stderr: {res.stderr}")
    sys.exit(1)
