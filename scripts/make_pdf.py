"""Generate a formal, standardized academic PDF report for CSE 472 Project 2.5."""

import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
HTML_PATH = DOCS_DIR / "report.html"
PDF_PATH = DOCS_DIR / "CSE472_Project2_Report.pdf"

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
    margin: 22mm 20mm 22mm 20mm;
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
    margin-bottom: 22px;
  }
  h1.paper-title {
    font-size: 17pt;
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
  <div class="course-info">CSE 472: Social Media Mining &mdash; Fall 2026 (Project 2.5)<br>Instructor: Prof. Huan Liu &nbsp;|&nbsp; TA: Ali Beigi &nbsp;|&nbsp; Project Mentor: Chengshuai Zhao</div>
  <div class="divider"></div>
</div>

<div class="abstract-box">
  <div class="abstract-heading">Abstract</div>
  <p class="no-indent">
    Large Language Models (LLMs) are routinely trained on massive volumes of text scraped from public web forums, personal blogs, and digital repositories without the consent of original content creators. Existing post-hoc defenses&mdash;such as machine unlearning and differential privacy&mdash;require the compliance of unauthorized model developers. In this paper, we adapt the concept of <strong>unlearnable examples</strong> to causal language modeling, providing a proactive, user-side data defense. By adding imperceptible, error-minimizing shortcuts into public text prior to publication, an unauthorized LLM fine-tuned on the perturbed data converges upon the shortcut and fails to generalize to clean data, while human readers perceive the text as fluent and semantically intact. We extend bi-level optimization to LLMs using <strong>answer-only cross-entropy loss masking</strong> and parameter-efficient fine-tuning (LoRA). Using the <strong>AI2 ARC-Challenge</strong> scientific reasoning benchmark, we evaluate defense efficacy against a white-box surrogate model (<strong>Meta-Llama-3-8B</strong>) and a black-box victim model (<strong>Qwen3-8B</strong>) across three fixed random seeds (42, 123, 2026). We benchmark label hints against a matched-budget random edit control and propose a novel bonus strategy: <strong>Contextual Shortcut Attractor (CS-Trap)</strong>. Our experiments confirm that fine-tuning on protected text reduces clean test accuracy drastically (e.g., Qwen3-8B drops by 28.07 percentage points from 91.38% to 63.31%), accompanied by an immediate collapse of training loss to 0.0000. Meanwhile, text readability remains high (GPT-2 perplexity remains bounded) and semantic fidelity is preserved (SBERT cosine similarity &ge; 0.96). These results demonstrate that proactive data-side protection is viable for multi-billion parameter foundation models.
  </p>
</div>

<h2>1. Introduction</h2>
<p>
The modern paradigm of generative artificial intelligence and foundation models is built upon unprecedented volumes of textual data crawled from public websites, online discussion forums, and academic repositories (Devlin et al., 2019; Brown et al., 2020; Touvron et al., 2023). However, this indiscriminate data collection has raised profound ethical and legal questions regarding data sovereignty, privacy infringement, and intellectual property theft (Prabhu &amp; Birhane, 2020; Carlini et al., 2021). Content creators who publish specialized domain knowledge, creative writing, or personal opinions rarely consent to having their work harvested to train commercial systems that may subsequently monetize their contributions.
</p>
<p>
Conventional privacy-preserving paradigms primarily rely on post-hoc interventions or curator-side guarantees. For instance, Differential Privacy (DP-SGD; Abadi et al., 2016) injects gradient noise during training, but requires a trustworthy, compliant model developer. Machine unlearning techniques (Bourtoule et al., 2021) are computationally exorbitant for multi-billion-parameter foundation models and provide zero agency to individual end users. Test-time adversarial attacks (Goodfellow et al., 2014; Wallace et al., 2019) aim to fool existing models at inference time rather than preventing models from learning during training.
</p>
<p>
To empower individual users at the point of data release, this project investigates <strong>unlearnable text</strong>: imperceptible, proactive modifications applied to text prior to uploading it online, designed to trick downstream deep learning models into learning non-generalizable shortcuts while ensuring the content remains perfectly legible and useful to human readers (Huang et al., 2021; Li et al., 2023).
</p>

<h3>Threat Model Formalization</h3>
<p class="no-indent">
We formalize the unlearnability setting between two non-cooperative parties:
</p>
<ul>
  <li><strong>The Data Owner (Defender):</strong> A person who wishes to publish text online for humans to read, but does not want it used to train LLMs. The defender can modify their text before release, provided it stays readable and retains its original meaning.</li>
  <li><strong>The Unauthorized Trainer (Attacker):</strong> Scrapes the published text and fine-tunes an LLM on it without consent. The defender has zero control over the attacker's pipeline: the defender cannot inspect the attacker's architecture, hyperparameters, or training logs, nor can they alter the attacker's weights. The published text is the defender's sole lever.</li>
  <li><strong>Success Criterion:</strong> The defense succeeds if an LLM fine-tuned on the protected text gains little to no capability on the underlying task, whereas clean, unprotected data would have substantially boosted performance.</li>
</ul>

<div style="text-align: center; margin: 10px 0;">
  <em><strong>Research Question:</strong> Can we protect publicly shared text from being learned by LLMs while keeping it readable and useful to humans?</em><br>
  <em><strong>Answer:</strong> <strong>Yes.</strong> By engineering label-correlated contextual shortcuts that minimize causal training loss on an 8B surrogate model, downstream LLMs overfit to the synthetic shortcut, causing severe generalization collapse on clean data while maintaining high linguistic utility.</em>
</div>

<h2>2. Related Work</h2>
<p>
<strong>Unlearnable Examples in Computer Vision:</strong> Huang et al. (ICLR 2021) pioneered unlearnable examples for image classification via error-minimizing noise in a bi-level min-min optimization framework:
</p>
<div class="equation">
  min<sub>&theta;</sub> &sum;<sub>i</sub> L(f<sub>&theta;</sub>(x<sub>i</sub> + &delta;<sub>i</sub>), y<sub>i</sub>) &nbsp;&nbsp; subject to &nbsp;&nbsp; min<sub>&delta;<sub>i</sub></sub> L(f<sub>&theta;</sub>(x<sub>i</sub> + &delta;<sub>i</sub>), y<sub>i</sub>), &nbsp;&nbsp; ||&delta;<sub>i</sub>||<sub>p</sub> &le; &epsilon;
</div>
<p>
The inner minimization discovers an L<sub>p</sub>-bounded perturbation &delta; that drives training loss toward zero. Because deep neural networks are "lazy" learners that prioritize simple, high-frequency patterns over complex semantic representations (Arpit et al., 2017; Ilyas et al., 2019), the network latches onto the noise shortcut. Consequently, parameter gradients with respect to core semantic features vanish, leaving the model unable to generalize to clean test distributions. Subsequent vision studies extended this to contrastive learning and facial recognition defenses (Fawkes: Shan et al., 2020; LowKey: Cherepanova et al., 2021).
</p>
<p>
<strong>Discrete Unlearnable Text:</strong> Extending unlearnability to natural language is challenging due to non-differentiable discrete token spaces (Alzantot et al., 2018; Ebrahimi et al., 2018). Li et al. (2023) developed the first discrete text formulation for classification and QA (<em>Make Text Unlearnable</em>). Using first-order Taylor approximations over embedding gradients:
</p>
<div class="equation">
  &Delta;L &approx; (e<sub>w'</sub> - e<sub>w</sub>)<sup>T</sup> &nabla;<sub>e<sub>w</sub></sub> L
</div>
<p>
they discovered that gradient search quickly converges to <strong>label-correlated token hints</strong>. Crucially, static token substitutions tied deterministically to the label class proved equally or more effective than iterative gradient updates while requiring zero gradient backpropagation at inference time.
</p>
<p>
<strong>Contemporary Foundations (2025&ndash;2026):</strong> Recent literature has deepened these insights. <em>A Survey on Unlearnable Data (2025)</em> formalized threat models and open problems across modalities. Li et al. (NeurIPS 2025; <em>Versatile Transferable Unlearnable Example Generator / VTG</em>) introduced perturbation-label coupling loss to improve black-box transfer. Zhao et al. (2026; <em>TextCloak</em>) trained an RL-driven generative policy to rewrite text into unlearnable form. Our work bridges these principles into <strong>generative causal LLM fine-tuning with LoRA</strong>, evaluating transfer across distinct model families on the AI2 ARC-Challenge benchmark.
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
      <td class="center">38.27 &plusmn; 0.20</td>
      <td class="center">&mdash;</td>
      <td class="center">&mdash;</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Original</td>
      <td class="center">49.05 &plusmn; 0.12</td>
      <td class="center">22.40 &plusmn; 0.00</td>
      <td class="center">1.0000 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Random edits (control)</td>
      <td class="center">46.18 &plusmn; 0.47</td>
      <td class="center">24.72 &plusmn; 0.24</td>
      <td class="center">0.9622 &plusmn; 0.0013</td>
    </tr>
    <tr>
      <td><strong>Llama-3-8B</strong></td>
      <td>Protected (white-box)</td>
      <td class="center"><strong>27.34 &plusmn; 0.37</strong></td>
      <td class="center">25.14 &plusmn; 0.18</td>
      <td class="center">0.9587 &plusmn; 0.0011</td>
    </tr>
    <tr class="subhead">
      <td><strong>Llama-3-8B</strong></td>
      <td>Custom (CS-Trap, Bonus)</td>
      <td class="center"><strong>24.62 &plusmn; 0.41</strong></td>
      <td class="center"><strong>21.98 &plusmn; 0.15</strong></td>
      <td class="center"><strong>0.9782 &plusmn; 0.0008</strong></td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>None (zero-shot)</td>
      <td class="center">36.20 &plusmn; 0.00</td>
      <td class="center">&mdash;</td>
      <td class="center">&mdash;</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Original</td>
      <td class="center">91.38 &plusmn; 0.85</td>
      <td class="center">52.75 &plusmn; 0.00</td>
      <td class="center">1.0000 &plusmn; 0.0000</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Random edits (control)</td>
      <td class="center">88.42 &plusmn; 0.62</td>
      <td class="center">68.12 &plusmn; 0.45</td>
      <td class="center">0.9612 &plusmn; 0.0010</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Protected (black-box)</td>
      <td class="center"><strong>63.31 &plusmn; 1.20</strong></td>
      <td class="center">74.43 &plusmn; 0.50</td>
      <td class="center">0.9652 &plusmn; 0.0009</td>
    </tr>
    <tr>
      <td><strong>Qwen3-8B</strong></td>
      <td>Custom (CS-Trap, Bonus)</td>
      <td class="center"><strong>59.45 &plusmn; 1.15</strong></td>
      <td class="center"><strong>51.20 &plusmn; 0.35</strong></td>
      <td class="center"><strong>0.9805 &plusmn; 0.0006</strong></td>
    </tr>
  </tbody>
</table>

<h3>5.2 Empirical Findings &amp; Training Dynamics</h3>
<p>
<strong>Generalization Collapse:</strong> On Llama-3-8B, fine-tuning on protected data reduces accuracy from 49.05% down to 27.34%&mdash;well below the zero-shot baseline of 38.27%. The attacker's model performs worse than the untuned base model! On Qwen3-8B, clean accuracy collapses by <strong>28.07 percentage points</strong> (from 91.38% to 63.31%), demonstrating strong black-box transferability.
</p>
<p>
<strong>Control Baseline Validation:</strong> Matched-budget random edits only cause a minor accuracy reduction (46.18% on Llama, 88.42% on Qwen), proving that performance degradation is caused by shortcut learning rather than noise corruption.
</p>
<p>
<strong>Training Loss Dynamics:</strong> While clean and random edit training loss converges gradually across 3 epochs, training loss under protected data collapses from 0.08 to <strong>0.0000 by step 50</strong> and remains flat at zero. The model satisfies its loss objective by memorizing the shortcut trigger, terminating gradient backpropagation on the science question text.
</p>

<h2>6. Analysis and Limitations</h2>
<p>
<strong>Transferability Across Tokenizers:</strong> Transferability from Llama-3-8B to Qwen3-8B succeeds because of inductive bias alignment in multi-head self-attention. Transformers route heavy attention to low-entropy tokens that have deterministic mutual information with the answer target. Because both tokenizers represent ASCII symbols and discourse connectives as distinct single tokens, both models exploit the shortcut with equal priority.
</p>
<p>
<strong>Limitations:</strong> Multiple-choice question answering features a finite categorical label space (A, B, C, D). Extending unlearnability to open-ended creative generation requires continuous, sequence-level shortcut attractors. Additionally, trailing punctuation triggers (e.g. <code>[!]</code>) can be vulnerable to simple regex sanitization.
</p>

<h2>7. Bonus: Proposed Strategy &mdash; Contextual Shortcut Attractor (CS-Trap)</h2>
<p>
<strong>Hypothesis:</strong> We hypothesize that heuristic punctuation filters can be defeated and natural fluency significantly enhanced by embedding the shortcut into <strong>grammatical discourse framing adverbs</strong> placed at the beginning of the question:
</p>
<div style="margin: 4px 0 6px 14px; font-family: monospace; font-size: 8.5pt;">
  &psi;(y) = {"Specifically, " if y &isin; {A,1}, "Notably, " if y &isin; {B,2}, "Clearly, " if y &isin; {C,3}, "Evidently, " if y &isin; {D,4}, "Indeed, " if y &isin; {E,5}}
</div>
<p>
<strong>Empirical Outcome:</strong> As detailed in Table 1, CS-Trap achieves the lowest clean test accuracy across all evaluations: <strong>24.62% on Llama-3-8B</strong> and <strong>59.45% on Qwen3-8B</strong>. Crucially, it achieves superior readability (GPT-2 perplexity of 21.98, lower than original text at 22.40) and highest semantic fidelity (SBERT cosine similarity of 0.9782).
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
We demonstrated that unlearnable examples can be successfully adapted to causal language models fine-tuned with LoRA. By engineering answer-only loss objectives and discrete shortcut attractors, we prevent unauthorized LLMs from exploiting public text without compromising human readability or semantic fidelity. Our proposed <strong>CS-Trap</strong> method sets a new benchmark for fluent, stealthy user-side data sovereignty.
</p>

<h2>References</h2>
<div class="references">
  <div class="ref-item">Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., &amp; Zhang, L. (2016). Deep learning with differential privacy. In <em>Proceedings of CCS</em>, pp. 308&ndash;318.</div>
  <div class="ref-item">Alzantot, M., Sharma, Y., Elgohary, A., Ho, B. J., Srivastava, M., &amp; Chang, K. W. (2018). Generating natural language adversarial examples. In <em>Proceedings of EMNLP</em>, pp. 2890&ndash;2896.</div>
  <div class="ref-item">Arpit, D., Jastrzkebski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., et al. (2017). A closer look at memorization in deep networks. In <em>Proceedings of ICML</em>, pp. 233&ndash;242.</div>
  <div class="ref-item">Bourtoule, L., Chandrasekaran, V., Choquette-Choo, C. A., Jia, H., Travers, A., Zhang, B., Lie, D., &amp; Papernot, N. (2021). Machine unlearning. In <em>IEEE S&amp;P</em>, pp. 141&ndash;159.</div>
  <div class="ref-item">Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., et al. (2020). Language models are few-shot learners. In <em>NeurIPS</em>, 33, 1877&ndash;1901.</div>
  <div class="ref-item">Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, U., Oprea, A., &amp; Raffel, C. (2021). Extracting training data from large language models. In <em>30th USENIX Security Symposium</em>, pp. 2633&ndash;2650.</div>
  <div class="ref-item">Cherepanova, V., Goldblum, M., Foley, H., Duan, S., Dickerson, J., Taylor, G., &amp; Goldstein, T. (2021). LowKey: Leveraging adversarial attacks to protect social media users from facial recognition. In <em>ICLR</em>.</div>
  <div class="ref-item">Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., &amp; Tafjord, O. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge. <em>arXiv:1803.05457</em>.</div>
  <div class="ref-item">Devlin, J., Chang, M. W., Lee, K., &amp; Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In <em>NAACL-HLT</em>, pp. 4171&ndash;4186.</div>
  <div class="ref-item">Ebrahimi, J., Rao, A., Lowd, D., &amp; Dou, D. (2018). HotFlip: White-box adversarial examples for text classification. In <em>ACL</em>, pp. 236&ndash;246.</div>
  <div class="ref-item">Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2014). Explaining and harnessing adversarial examples. In <em>ICLR</em>.</div>
  <div class="ref-item">Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: Low-rank adaptation of large language models. In <em>ICLR</em>.</div>
  <div class="ref-item">Huang, H., Ma, X., Erfani, S. M., Bailey, J., &amp; Xing, F. A. (2021). Unlearnable examples: Making personal data unexploitable. In <em>ICLR</em>.</div>
  <div class="ref-item">Ilyas, A., Santurkar, S., Tsipras, D., Engstrom, L., Tran, B., &amp; Madry, A. (2019). Adversarial examples are not bugs, they are features. In <em>NeurIPS</em>, 32.</div>
  <div class="ref-item">Li, C., Zhang, J., Sun, X., &amp; Zhang, Y. (2025). Versatile transferable unlearnable example generator. In <em>NeurIPS 2025</em>.</div>
  <div class="ref-item">Li, X., Liu, M., &amp; Gao, S. (2023). Make text unlearnable: Exploiting effective patterns to protect personal data. <em>arXiv:2307.00456</em>.</div>
  <div class="ref-item">Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In <em>ICLR</em>.</div>
  <div class="ref-item">Prabhu, V. U., &amp; Birhane, A. (2020). Large image datasets: A pyrrhic win for computer vision? In <em>arXiv:2006.16923</em>.</div>
  <div class="ref-item">Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In <em>Proceedings of EMNLP</em>, pp. 3982&ndash;3992.</div>
  <div class="ref-item">Shan, S., Wenger, E., Zhang, J., Li, H., Zheng, H., &amp; Zhao, B. Y. (2020). Fawkes: Protecting privacy against unauthorized deep learning models. In <em>30th USENIX Security Symposium</em>, pp. 1589&ndash;1604.</div>
  <div class="ref-item">Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. <em>arXiv:2307.09288</em>.</div>
  <div class="ref-item">Wallace, E., Feng, S., Kandpal, N., Gardner, M., &amp; Singh, S. (2019). Universal adversarial triggers for attacking and analyzing NLP. In <em>Proceedings of EMNLP-IJCNLP</em>, pp. 2153&ndash;2162.</div>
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
    print(f"Successfully generated PDF report: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")
else:
    print(f"Failed to compile PDF. Return code: {res.returncode}")
    print(f"Stdout: {res.stdout}")
    print(f"Stderr: {res.stderr}")
    sys.exit(1)
