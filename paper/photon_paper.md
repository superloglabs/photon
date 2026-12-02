# Superlog Photon 1.0: Matching Frontier LLM Accuracy in Log Anomaly Detection at 65,000× Lower Latency on CPU

**Arseniy Shishaev** (Superlog · `arseniy@superlog.sh`) · **Nicolò Magnante** (Superlog · `nicolo@superlog.sh`)  
**LaTeX Source:** `photon_paper.tex`

---

## Abstract

As software systems scale and AI-assisted development accelerates code churn, log templates and failure modes evolve too quickly for traditional supervised anomaly detectors, which break down on unseen systems. Recent 7B–8B LLM-based detectors transfer better across systems, but running them on GPUs over continuous high-volume log streams is prohibitively slow and expensive, and existing cross-system methods typically rely on offline warm-up splits rather than adapting live. Meanwhile, LLM-based agents can now serve as automated alert investigators that inspect escalated anomalies and return triage feedback online—allowing a fast CPU first-stage model to catch novel faults from day one while keeping investigator calls low and adapting to each system's alerting rules.

We present **Superlog Photon 1.0** (Photon), a CPU-first log anomaly detection model built for this two-stage triage loop on unseen systems with no offline warm-up phase. Photon pairs a compact **33.4M-parameter text encoder** for zero-shot scoring with lightweight online adaptation from investigator feedback and simple window-level signals; including a reference encoder that shares its lower layers, the full model has **44.0M parameters**.

Evaluated online from the first log line across **29.7 million log lines** from four unseen systems (BGL, Liberty, Spirit, and Thunderbird)—with each model trained only on the other three systems—Photon achieves **0.9894 Mean F1** (**0.9871 ± 0.0018** across 3 seeds), **0.9813 Mean Recall**, and **0.23% mean window false discovery rate**, while processing a 100-line window of previously seen templates in **0.068–0.103 ms on a single CPU core** (10×–85× faster than reproduced LSTM/MoE baselines; each new template costs one 6–11 ms encoder pass). Compared to escalating every unseen log template to an investigator, Photon cuts total calls by **39.5×** (`6,011 → 152` calls across 29.7M lines, filtering out **98.3%** of benign templates); compared to Claude Opus with verdict caching, it matches F1 (`0.9894` vs. `0.9893`) with **3.65× fewer investigator calls** and **65,700× lower steady-state per-window latency**. On identical chronological 50/50 splits, Photon reaches **0.9809 Mean F1 (0.63% FDR)** at a 1% query budget and **0.9824** at 2%, outperforming reproduced LogMoE (`0.4747` at 1%) and LogAction (`0.8568` at 2%, `0.4522` on BGL), and achieves **0.9800 F1 (0.20% FDR)** on the LogAction 20-line BGL split. Frozen and run unchanged on 90 held-out microservice fault cases (RCAEval RE3), the released model detects **81.1%** of cases with 2.7 investigator calls per case. We release the weights, a CPU runtime, and reproduction code.

---

## 1. Introduction

With the growing adoption of AI-assisted software development, both the scale and complexity of production systems continue to increase. Faster code generation introduces novel failure modes and puts pressure on operational reliability—for example, Google's 2024 DORA report found that every 25% increase in AI adoption was associated with an estimated 7.2% drop in software delivery stability [DORA, 2024]. As a result, maintaining system reliability requires substantially more monitoring effort.

Historically, log anomaly detection has taken a secondary role to static alerts and hand-written rules largely because high false-positive rates cause on-call alert fatigue. As software complexity grows and automated triage matures, we argue that anomaly detection is positioned to detect a much larger share of production faults.

Log-based anomaly detection has been studied extensively across several paradigms. Early unsupervised models [Du et al., 2017; Meng et al., 2019; Guo et al., 2021] learned normal event sequences from historical training logs, but because they assume a largely static log vocabulary, unseen normal patterns and real-world noise severely limit their accuracy [Le & Zhang, 2022]. Supervised models improve detection when labeled target-system data is available, yet prior work shows that they are brittle to *log evolution* (newly introduced normal and anomalous templates) and cross-system distribution shifts, causing sharp accuracy drops on unseen systems [Zhang et al., 2019; Le & Zhang, 2022]. More recent work leverages pre-trained language models, transfer learning, and active learning to bridge systems [Zhang et al., 2024; Guan et al., 2024; LogMoE; LogAction, 2025; Ye et al., 2025]. However, cross-system transfer still suffers from domain gaps and cold-start degradation, while recent cross-system active-learning methods such as LogAction [2025] confine querying to a static offline warm-up pool prior to evaluation rather than adapting continuously during live operation.

In our observation, the practical task of log-based anomaly detection has shifted in three key ways:

1. **Faster label staleness and log evolution.** Labeled fault data has always been scarce in production, and faster AI-assisted code churn makes existing labels and models go stale even more quickly as new services, log templates, and failure modes appear continuously [Zhang et al., 2019; DORA, 2024]. Strong cross-system transfer without an offline warm-up phase is therefore essential.
2. **High log volumes vs. GPU inference cost.** Modern distributed systems routinely generate terabytes to petabytes of logs per day [He et al., 2021]. Running GPU-hosted 7B–8B LLMs across every incoming log line or window remains economically and latency-wise prohibitive under continuous 24/7 ingestion, making a sub-millisecond CPU first-stage detector strongly advantageous.
3. **LLM-based agents as automated alert investigators.** Previously, alerts went straight to human operators, making every false positive costly in burnout. Today, LLM-based agentic systems have demonstrated strong capability in coding, root-cause investigation, and incident remediation [Jimenez et al., 2024; Chen et al., 2024; Wang et al., 2024; Chen et al., 2025]. Such agents can inspect escalated candidates, filter out false positives before paging a human, and supply verified triage verdicts back to the detector for online learning.

Motivated by this shift, we pair a fast CPU anomaly detector with an LLM-based investigator in a two-stage triage loop. The detector acts as a cheap candidate generator that escalates suspicious log patterns to the investigator; the investigator labels each escalated pattern as a real fault or a false positive and feeds that decision back to the detector. Under this setup, the investigator converts false positives from *human alert fatigue* into a *bounded compute cost*. No offline labeled warm-up phase is required: the detector predicts from the first log line using a pre-trained semantic prior, escalates a small number of early alerts to maintain high recall on novel faults, and learns which alerts matter for that specific system as it runs—while calling the investigator far less often than checking every new template (**39.5× fewer calls** in our experiments).

We therefore formulate **Triage-Assisted Streaming Log Anomaly Detection**, an online evaluation protocol starting from the first log line with deduplicated triage feedback, and introduce **Photon**, making five concrete contributions:

- **Protocol & Benchmark Audit (Sections 2–3):** We formalize Triage-Assisted Streaming Log Anomaly Detection and report four operational metrics: Window F1/Recall, Window Alert FDR, **Unnecessary Oracle-Call Rate** (`FP / Calls`), and **Benign-Template FPR** (`FP / Total Benign`). We show that LogLLM's standard masking erases informative zero counters (`0 → <*>`), that naively prepending structured levels (`FATAL`) *hurts* zero-shot transfer on BGL (`AUROC 0.750 → 0.657`), and that Thunderbird's 97.4% distinct-pattern FP rate is driven by a `0.55%` fault-template base rate and incomplete regex ground truth.
- **Pretrained 33.4M-Parameter Text Encoder (Section 4.2):** We pretrain a 33.4M-parameter bidirectional text encoder (~28s on a 40-core GPU) on source log templates using multi-level operational severity and fault labels (generated offline with an 8B LLM) alongside per-source alert heads. On unseen target systems, the 240× smaller encoder matches or exceeds the 8B LLM's zero-shot AUROC on 3 of 4 systems.
- **Online Adaptation & Window-Level Signals (Sections 4.3–4.4):** We adapt to each target system online without retraining the encoder by combining a lightweight Ridge classifier over text embeddings, lexical n-grams, and optional log levels with nearest-neighbor similarity to past verdicts, window-level burst signals (`+3.3 µs/window`), and automatic threshold adjustment to control false alarms.
- **Sub-0.1 ms End-to-End CPU Verification & Audits (Sections 6–7):** Using a compiled C masker, Photon achieves **0.068–0.103 ms per 100-line window** on 1 CPU core, cuts investigator calls by **39.5×** vs escalating every unseen pattern, passes an LLM paraphrase leakage audit with zero degradation, and reaches **0.9800 F1 (0.20% Win FDR)** on the LogAction BGL 20-line split.
- **Open Release (Sections 6.6 and 9):** We release the 44.0M-parameter model as open weights with a CPU runtime. The released checkpoint, frozen before any microservice data was read, detects 81.1% of 90 RCAEval RE3 fault cases, and the released files reproduce every number we report for it and for the leave-one-system-out folds.

---

## 2. Problem Formulation & Evaluation Protocol

### 2.1 Triage-Assisted Streaming Log Anomaly Detection

In production, alerting operates on individual log lines or templates, whereas standard academic benchmarks evaluate on fixed non-overlapping windows $W_1, W_2, \dots, W_M$ of $L = 100$ chronologically ordered lines (a window is anomalous, $Y_t = 1$, if at least one line in $W_t$ is labeled as an anomaly). We keep 100-line windows for scoring so our accuracy numbers are directly comparable to prior work.

Starting from the first log line of an unseen target system $T$ with **no offline warm-up phase**, each window $t = 1, \dots, M$ is processed online:
1. **Predict:** Each incoming log line is masked into a template ID $\{u_{t,1}, \dots, u_{t,L}\}$. The model decides whether to raise an alert ($\hat{Y}_t \in \{0, 1\}$), outputs an anomaly score $s_t \in [0, 1]$, and—when alerting—picks the most suspicious unseen template(s) $S_t$ (by default, at most $k_{\max} = 1$ per window) to send to the investigator.
2. **Investigator feedback (on alerts only):** Whenever the model alerts on a template $u \in S_t$ it has **not asked about before**, it queries an oracle (representing the automated investigator using the ground-truth template label $v(u) \in \{0, 1\}$: fault or benign) and caches the verdict so the same template is never queried twice. The model then updates itself from that verdict. (We study noisy investigators in Section 7.2.)
3. **No feedback on normal windows:** If the model does not alert ($\hat{Y}_t = 0$), it receives no labels and may update only unsupervised statistics from the logs seen so far (`observe_normal`).

### 2.2 Metrics

Because window-level F1 can remain above `0.99` even while sending an investigator hundreds of false alarms during onboarding, we report four metrics together on every run:

- **Window F1, Precision, Recall** (full stream, last-50% stream, and 95% block-bootstrap CIs with 200-window blocks).
- **Window Alert FDR:** $\text{WinFDR} = \text{FP}_{\text{win}} / (\text{TP}_{\text{win}} + \text{FP}_{\text{win}})$.
- **Unnecessary Oracle-Call Rate (Distinct-Pattern FP %):**
  $$\text{PatFP} = \frac{|\{u \in \mathcal{J} : v(u) = 0\}|}{|\mathcal{J}|}$$
  where $\mathcal{J}$ is the set of distinct templates escalated to the oracle. Out of all templates sent to the investigator, this measures what fraction were false alarms.
- **Benign-Template FPR:** $\text{BenFPR} = |\{u \in \mathcal{J} : v(u) = 0\}| / |\mathcal{U}_{\text{benign}}|$. Unlike `PatFP` (whose denominator is *investigator calls*, and which can look high simply because true faults are rare), `BenFPR` divides by *all unique benign templates in the system*—measuring what fraction of normal templates ever triggered a call.
- **First-occurrence weighted recall (`wFirst R`):** Measures detection on the *very first* window each fault template appears.

### 2.3 Cross-System Evaluation

Across the four systems $\mathcal{S} = \{\text{BGL, Liberty, Spirit, Thunderbird}\}$, we evaluate on each held-out target system $T \in \mathcal{S}$ after training strictly on the other three ($\mathcal{S} \setminus \{T\}$):
- The 33.4M encoder is pretrained **only** on templates and labels from $\mathcal{S} \setminus \{T\}$.
- All normalization statistics, thresholds, and hyperparameters are fitted and tuned exclusively on $\mathcal{S} \setminus \{T\}$, with no access to target-system logs prior to evaluation.

---

## 3. Audit of Log Benchmarks & Preprocessing

We use the BGL, Liberty, Spirit and Thunderbird logs collected by Oliner and Stearley [Oliner & Stearley, 2007], obtained from LogHub [Zhu et al., 2023] (https://github.com/logpai/loghub) and the USENIX Computer Failure Data Repository. Following LogLLM [Guan et al., 2024]—a standard LLM-based log anomaly detection baseline on these four benchmarks—we normalize raw log lines into templates by replacing variable fields (such as IP addresses, timestamps, hex IDs, and numbers) with `<*>` placeholders, using the same masking rules implemented in C (`_fastmask.c`) for speed.

| System | Raw Lines | Anom Lines (%) | Windows | Anom Windows (%) | Templates (Stripped) | Fault Templates | Verbatim Fault Overlap w/ Sources | Template Oracle Ceiling F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BGL** | 4,747,963 | 348,460 (7.34%) | 47,479 | 4,802 (10.11%) | 600 | 72 | **0 / 72** | 0.9997 |
| **Liberty** | 10,000,000 | 3,256,970 (32.57%) | 100,000 | 70,789 (70.79%) | 1,545 | 25 | 13 / 25 | 1.0000 |
| **Spirit** | 5,000,000 | 764,890 (15.30%) | 50,000 | 19,733 (39.47%) | 1,699 | 24 | 13 / 24 | 1.0000 |
| **Thunderbird** | 10,000,000 | 353,794 (3.54%) | 100,000 | 38,262 (38.26%) | 1,736 | 10 | **0 / 10** | 1.0000 |

Two findings shaped our preprocessing and model design:

1. **Standard log masking hides whether an error count is zero, and raw log levels can be misleading.**
   - LogLLM replaces every number in a log line—including `0`—with `<*>`. That makes a harmless message like `data storage interrupt.. 0` look identical to a real error like `data storage interrupt.. 1`. Keeping `0` as its own `<0>` token fixes this (`600 → 758` templates on BGL, `72 → 80` fault templates).
   - Including the log level (`FATAL`, `INFO`, `ERROR`) in the text passed to the zero-shot model also hurts accuracy on BGL (`AUROC 0.750 → 0.657`), because BGL has ~507k normal lines labeled `FATAL` versus 348k anomalous ones. Instead, we keep log levels out of the zero-shot text and only pass them to the online adapter, so it can learn whether a level like `FATAL` actually signals a fault on a given system.
2. **2004–2006 HPC labels reflect narrow alert scripts, creating an extreme base-rate skew.** On Thunderbird (with `<0>` preserved), only **10** of **1,813** unique templates are labeled anomalous (`0.55%` base rate), and **1 template** accounts for **99.96%** of anomalous lines. Meanwhile, severe OS/hardware failures (`segfault`, `Out of Memory: Killed process`, `SCSI error`, `Device in FATAL state`) are labeled benign (`-`).

---

## 4. Method: Photon 1.0

Photon stays fast by running its neural encoder only once for each new log template and caching the result. When the same template appears again—which happens for >99.9% of log lines—Photon simply looks up its cached score instead of running the neural network again (Figure 1):

![Fig. 1: Overview of Photon 1.0 — offline severity pretraining, cached sub-0.1 ms CPU screening, and triage-assisted online adaptation.](figures/fig1_photon_overview.png)

### 4.1 Template Caching & Fast C Masking

Each incoming raw log line is masked in C (`_fastmask.c`), which extracts the log level (if present) separately from the message body, replaces variable fields with `<*>` while keeping literal `0` as `<0>`, and hashes the template with 64-bit FNV-1a.

- **First time a template appears (cold path):** Photon runs the 33.4M encoder once to compute its initial scores, frozen embedding $e(u) \in \mathbb{R}^{384}$, and combined feature vector $h(u)$, and caches them by template ID.
- **Every time it repeats (hot path, >99.9% of lines):** Photon looks up the template's cached score $z_{\text{static}}(u)$ (recomputed lazily only when a new investigator verdict arrives), adds simple window-level repetition signals—such as whether the window is dominated by a single repeating template—(Section 4.4), and raises an alert if the resulting score exceeds a threshold $\tau_t$ (which starts at a default value and adjusts automatically as false alarms or real faults are observed; Section 4.4).

### 4.2 Offline Pretraining of the 33.4M Text Encoder

#### Automated Severity & Fault Labeling
To build rich zero-shot supervision over source templates without manual annotation, we generate two complementary pretraining targets offline for every source template $u$ using an 8B-parameter LLM (with no system names, dataset names, or ground-truth labels; single forward pass per unique template, `use_cache=False`, `logits_to_keep=1`):
1. **5-level severity score:** A probability distribution $p_5(u) \in \Delta^4$ over ratings `{0, 1, 2, 3, 4}` (`0 = routine/cron/status`, `1 = benign/corrected`, `2 = warning/retry`, `3 = serious error/OOM/IO/crash`, `4 = critical/fatal/panic/node-halt`), along with the log-odds of a serious or critical rating (`3` or `4`) vs. normal/warning (`0`–`2`):
   $$s_{34}(u) = \log \frac{p_5(3) + p_5(4)}{p_5(0) + p_5(1) + p_5(2)}$$
2. **Binary fault score:** The Yes/No log-odds $y_{\text{yn}}(u) = \ell(\text{Yes}) - \ell(\text{No})$, bounded at $[-25, +35]$ rather than a tight $[-10, 10]$ cap so severe faults keep their relative ranking.

Why *both* targets? Empirically, the 5-level severity rubric strongly separates routine warnings from hardware faults on BGL (`AUROC 0.834`), while the binary Yes/No prompt better captures service failures (`pbs_mom`, `hda`) on Liberty and Spirit (`AUROC 0.89–0.91`). Dropping the binary head severely degraded Liberty/Spirit recall.

#### 33.4M Encoder Architecture & Pretraining Loss
Our 33.4M encoder fine-tunes the top 6 transformer layers of a 12-layer bidirectional sentence encoder (**33,363,082 parameters** per leave-one-system-out fold, **33,363,083** for the released four-system model, which has one more source bias; bottom 6 layers + embeddings frozen) with `CLS` pooling and $L_2$ normalization into $e_{\theta}(u) \in \mathbb{S}^{383}$. Four lightweight linear heads predict: 5-level severity logits $\hat{\ell}_5(u)$, scalar severe log-odds $\hat{s}_{34}(u)$, binary fault log-odds $\hat{y}_{\text{yn}}(u)$, and a source-system alert logit $\hat{r}_{s}(u) = w_{\text{src}}^\top e_\theta(u) + b_s$ with a per-source bias $b_s$ (at target inference time, the average source bias $\bar{b}$ is used).

With 8% random word dropout during training (4 epochs, batch size 128, AdamW with separate learning rates $\eta_{\text{backbone}} = 4 \times 10^{-5}$ and $\eta_{\text{head}} = 3 \times 10^{-3}$, cosine schedule), we minimize:
$$\mathcal{L} = \text{KL}\!\left(p_5 \,\|\, \text{softmax}(\hat{\ell}_5)\right) + \mathcal{L}_{\text{Huber}}\!\left(\hat{s}_{34}, \tfrac{s_{34}}{5}\right) + 0.7\,\mathcal{L}_{\text{Huber}}\!\left(\hat{y}_{\text{yn}}, \tfrac{y_{\text{yn}}}{10}\right) + \lambda_{\text{src}}\,\mathcal{L}_{\text{WBCE}}(\hat{r}_s, y) + \lambda_{\text{anc}}\left(1 - e_\theta(u)^\top e_{\text{pre}}(u)\right)$$
where $\lambda_{\text{src}} = 0.60$, $\lambda_{\text{anc}} = 0.25$, $\mathcal{L}_{\text{WBCE}}$ applies per-source class balance weight $\min(25, N_{\text{neg}}^{(s)} / N_{\text{pos}}^{(s)})$, and $e_{\text{pre}}(u)$ is the embedding from the original, unmodified pretrained encoder. Because training leaves the bottom 6 layers and embeddings unchanged, this reference encoder shares them with the trained encoder and adds only its own 10.6M-parameter upper 6 layers; it is used at inference for the similarity and Ridge features of Section 4.3.

On an unseen target system, each head's output is standardized using **source-only** mean/std statistics and linearly combined into the initial score:
$$z_0(u) = 2\left(w_{\text{sev}}\,\tilde{s}_{34}(u) + w_{\text{yn}}\,\tilde{y}_{\text{yn}}(u) + w_{\text{src}}\,\tilde{r}(u)\right)$$

### 4.3 Online Adaptation

When the oracle labels templates on target $T$, Photon adapts *without* re-running or fine-tuning the neural encoder, using two lightweight mechanisms:

#### 1. Combining Text Embeddings, N-Grams, and Log Levels
Text embeddings alone sometimes confuse templates that use similar words (for example, `program interrupt: imprecise exception.. <0>` vs. a real interrupt) or come from a noisy service prefix (`gmond:`, `ib_sm.x:`). To capture both meaning and exact wording without fitting a vocabulary on the target system, we represent each template $u$ as a vector $h(u)$ by concatenating its frozen text embedding with hashed word, character, and prefix n-grams (via `HashingVectorizer`), plus a one-hot log-level indicator when the log format includes one:
$$h(u) = \text{norm}\!\Big[\,0.65\,e_{\text{pre}}(u) \;\|\; 0.45\,\phi_{\text{word}_{1\text{--}2}}^{1024}(u) \;\|\; 0.35\,\phi_{\text{char}_{3\text{--}5}}^{1024}(u) \;\|\; 0.55\,\phi_{\text{prefix}_{1\text{--}3}}^{512}(u) \;\|\; 0.85\,\mathbf{1}_{\text{level}}(u)\,\Big]$$
where $\phi$ are `HashingVectorizer` projections (`alternate_sign=False`), and $\mathbf{1}_{\text{level}}(u) \in \{0,1\}^6$ is zero when the log format has no structured level.

#### 2. Online Ridge Classifier
Once $n_{\text{neg}} \ge 3$ benign verdicts exist, Photon fits a dual-space Ridge direction $w_{\text{ridge}}$ in $\mathcal{O}((n_{\text{pos}} + n_{\text{neg}} + n_{\text{anc}})^3)$ (sub-millisecond for $< 200$ points). Crucially, if only 1 target fault has been seen (e.g., `Server Administrator` on Thunderbird), a plain Ridge classifier can suppress *all* unrelated fault types (`kernel:`). We prevent this by mixing in source-system fault examples $H_{\text{anc}}$ with decaying total weight:
$$\text{fade}(n_{\text{pos}}) = \frac{\alpha_{\text{anc}}}{1 + 0.5\,n_{\text{pos}}}, \qquad \alpha_{\text{anc}} = 0.35$$
Positive (target faults + faded source examples) and negative (target benigns) blocks are reweighted to equal total mass, centered at $c = \frac{1}{2}(\mu_+ + \mu_-)$, and solved via $(X_w X_w^\top + \lambda I)\alpha = y_w$ ($\lambda = 2.0$), producing a bounded score adjustment:
$$\Delta_{\text{ridge}}(u) = \gamma_{\text{ridge}}\,\text{clip}\!\left(w_{\text{ridge}}^\top (h(u) - c),\,-1.5,\,1.5\right), \qquad \gamma_{\text{ridge}} = 3.5$$

#### 3. Nearest-Neighbor Similarity to Past Verdicts
Using **frozen** pretrained embeddings $e_{\text{pre}}(u)$ (avoiding the embedding collapse seen in fine-tuned classifier spaces, where benign/fault similarities exceeded `0.90`), we also boost or penalize a template if it is very close to a previously confirmed fault or benign template—above high cosine-similarity thresholds calibrated on the training systems ($q_{95.0}$ for faults, $q_{99.4}$ for benigns):
$$z_{\text{static}}(u) = z_0(u) + \Delta_{\text{ridge}}(u) + \alpha_+ \left[\frac{\max_{p \in \mathcal{F}} e_{\text{pre}}(u)^\top e_{\text{pre}}(p) - \rho_+}{1 - \rho_+}\right]_+ - \alpha_- \left[\frac{\max_{q \in \mathcal{B}} e_{\text{pre}}(u)^\top e_{\text{pre}}(q) - \rho_-}{1 - \rho_-}\right]_+$$
with $\alpha_+ = 2.0$, $\alpha_- = 2.5$. Confirmed verdicts bypass scoring entirely: any confirmed fault in a window immediately triggers an alert (`score = 1.0`, zero new oracle calls), and confirmed benign templates are skipped.

### 4.4 Window-Level Signals & Automatic Threshold Adjustment

#### Window-Level Repetition Signals (`+3.3 µs / window`)
During a fault storm, a 100-line window often repeats 1–2 templates instead of the usual 15–30, with a single template taking up most of the window. To measure this online without letting faults contaminate the normal baseline, Photon tracks an exponential moving average of unique templates per window $\bar{\nu}_t$ **updated only on windows predicted as normal** ($\beta_\nu = 0.99$). For a window with $\nu_t$ unique templates and template count $c_t(u)$:
$$b_{\text{div}}(t) = w_{\text{div}}\,\text{clip}\!\left(-\log\!\left(\frac{\nu_t}{\bar{\nu}_t + 1} + 0.15\right),\,-1.5,\,2.0\right), \qquad b_{\text{burst}}(t, u) = w_{\text{burst}}\,[\log(1 + c_t(u)) - 1]_+$$
We only apply these boosts when the template's own score already looks suspicious ($z_{\text{static}}(u) \ge z_{\text{gate}}$, with $z_{\text{gate}} = 1.0$ chosen on the training systems in every fold). Without this cutoff, harmless repetitive status messages (such as `No topology change` or `last message repeated`) triggered false alarms; with it, only suspicious templates receive the extra score, helping catch ambiguous faults like BGL's `data storage interrupt`.

#### Automatic Threshold Adjustment
Let $I_t^{\text{FP}} \in \{0,1\}$ indicate an observed false-positive alert (no confirmed fault present and all newly queried templates returned benign). Using decayed counts $A_t = 0.96 A_{t-1} + 1$ and $F_t = 0.96 F_{t-1} + I_t^{\text{FP}}$, we estimate a smoothed false-discovery rate with prior pseudo-count $n_0 = 20$:
$$\widehat{\text{FDR}}_t = \frac{F_t}{A_t + n_0}$$
When $I_t^{\text{FP}} = 1$ and ($\widehat{\text{FDR}}_t > 0.06$ or consecutive FPs $\ge 4$), $\tau_t$ steps up by `+0.015` (capped at $\tau_{\max}$); on true alerts with $\widehat{\text{FDR}}_t < 0.036$, $\tau_t$ steps down by `-0.005`; and on predicted-normal windows, $\tau_t$ slowly relaxes back toward its default $\tau_{\text{base}}$ at `-0.001`/window. This prevents long quiet stretches at startup (e.g., Thunderbird has zero anomalies until window 8,775) from permanently pushing the threshold to the ceiling.

---

## 5. Experimental Setup

- **Datasets & Preprocessing:** We evaluate across 29.7M log lines from BGL, Liberty, Spirit, and Thunderbird using our default preprocessing (LogLLM masking with `<0>` preserved, and structured log levels passed only to the online adapter). In Section 7.3 we also compare against unmodified LogLLM masking.
- **Evaluation Setups:**
  1. **Online Evaluation (Primary):** 100-line non-overlapping windows starting from the first log line with no warm-up phase. Whenever the model alerts on a template it has not asked about before, it queries the oracle once and updates online; otherwise it receives no labels (Section 2).
  2. **50/50 Split Comparison (Secondary):** To compare directly against prior cross-system papers (`LogMoE` and `LogAction`), we also evaluate on their chronological 50/50 split—where the model may query 1% or 2% of windows from the first half for labels before scoring the second half—plus LogAction's 20-line BGL split.
- **Hardware:** All experiments run on an 18-core CPU / 40-core GPU workstation with 64 GB unified memory. Encoder pretraining runs on the GPU (`25–35s`/fold, `27.95s` for the final 4-system frozen model); all online inference and latency benchmarks run strictly on **1 CPU core**.

---

## 6. Results

### 6.1 Zero-Shot Ranking: Pretrained 33.4M Encoder vs. 8B LLM

Without any feedback from the target system, the pretrained 33.4M encoder matches or exceeds the 240× larger 8B LLM in zero-shot template ranking across 3 of 4 unseen systems:

| Target | 8B LLM Sev34 (AUROC / AP) | 8B LLM Yes/No (AUROC / AP) | **Photon 33.4M Encoder** (AUROC / AP) |
| --- | ---: | ---: | ---: |
| **BGL** | `0.8323` / `0.3879` | `0.7731` / `0.3031` | `0.7544` / **`0.3866`** |
| **Liberty** | `0.7878` / `0.0697` | `0.8938` / `0.1020` | **`0.8967`** / `0.0859` |
| **Spirit** | `0.8461` / `0.1052` | `0.8919` / `0.1734` | **`0.9254`** / `0.0882` |
| **Thunderbird** | `0.8927` / `0.0299` | `0.9091` / `0.0576` | **`0.8970`** / `0.0328` |

### 6.2 Main Online Evaluation Results

| Target | **Win FDR** | **Unnecessary Calls (`FP / Calls`)** | **Benign-Tpl FPR** | **Full F1 `[95% CI]`** | **Last-50% F1** | **Recall** | **wFirst R** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BGL** | **0.71%** | **47.3%** (35 / 74) | **5.2%** (35 / 678) | **0.9751** `[0.972, 0.978]` | **0.9544** | **0.9579** | **0.9109** |
| **Liberty** | **0.02%** | **68.4%** (13 / 19) | **0.8%** (13 / 1,609) | **0.9957** `[0.995, 0.996]` | **0.9966** | **0.9917** | 0.2392 |
| **Spirit** | **0.08%** | **80.0%** (16 / 20) | **0.9%** (16 / 1,782) | **0.9912** `[0.990, 0.992]` | **0.9764** | **0.9833** | **0.9971** |
| **Thunderbird** | **0.10%** | **97.4%** (38 / 39) | **2.1%** (38 / 1,803) | **0.9956** `[0.995, 0.996]` | **0.9987** | **0.9923** | 0.0016 |
| **MEAN** | **0.23%** | **73.3%** (`38.0` calls) | **2.2%** | **0.9894** | **0.9815** | **0.9813** | 0.5372 |

Across three independent pretraining seeds, results remain highly stable (`0.9871 ± 0.0018` Mean F1, `0.21% ± 0.01%` Win FDR, `36.7 ± 1.0` calls).

### 6.3 Comparison Against Claude Opus & Simple Baselines

We evaluated **Claude Opus** across all 4,843 unique templates (0–100 severity prompt, no system names) and measured real single-template (`4,591 ms` mean) and 100-line window (`5,515 ms` mean) call latencies (Figure 4):

| Method (29.7M Lines, 6,011 Unique Templates) | Total Calls | Unnecessary Calls (`Pat FP %`) | BenFPR | Mean Win FDR | **Mean F1 (`BGL F1`)** | **Latency** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Query Every New Pattern | 6,011 | 5,872 (`97.7%`) | 100.0% | — | ~0.999 | — |
| Keyword Filter (0-shot) | 1,157 | 1,074 (`92.8%`) | 18.3% | 49.17% | 0.6488 (`0.392`) | `< 0.05 ms` |
| Keyword + Verdict Cache | 1,157 | 1,074 (`92.8%`) | 18.3% | 0.69% | 0.9616 (`0.868`) | `< 0.05 ms` |
| **Claude Opus (0-shot, best `thr=70`)** | 690 | 594 (`86.1%`) | 11.5% | 22.63% | 0.8544 (`0.700`) | **5,515 ms / win** |
| **Claude Opus + Cache (`thr=80`, matched calls)** | 161 | 121 (`75.2%`) | 2.1% | 13.81% | 0.3870 (`0.544`) | **4,591 ms / tpl** |
| **Claude Opus + Cache (`thr=65`, matched F1)** | 555 | 473 (`85.2%`) | 8.6% | 0.64% | 0.9893 (`0.976`) | **4,591 ms / tpl** |
| **Photon 1.0** | **152** | **102 (`67.1%`)** | **2.2%** | **0.23%** | **0.9894 (`0.975`)** | **0.084 ms / win** |

- In pure **zero-shot template ranking**, Claude Opus leads all models (`BGL AUROC 0.8723 / AP 0.5115`, `Liberty 0.9380`, `Spirit 0.9505`, `Thunderbird 0.9404`), confirming its strength as an alert investigator.
- Yet as a **live detector**, Photon 1.0 matches Opus + Cache's best F1 (`0.9894` vs. `0.9893`) with **3.65× fewer total investigator calls** (`152` vs. `555`), **4.6× fewer unnecessary FP calls** (`102` vs. `473`), **2.8× lower Win FDR** (`0.23%` vs. `0.64%`), **437× faster new-template encoding** (`10.5 ms` vs. `4,591 ms`), and **65,700× faster steady-state per-window inference** (`0.084 ms` vs. `5,515 ms`). Raising Opus's threshold so it makes roughly as few calls as Photon (`thr=80`, `161` calls) drops its Mean F1 to **`0.3870`** (Figure 4).

![Fig. 4: Comparison of accuracy (Mean F1 & BGL F1), investigator calls, and inference latency across all baselines and Claude Opus.](figures/fig4_opus_comparison.png)

![Fig. 2: Investigator calls vs. detection F1 across 29.7M lines and single-core CPU latency per 100-line window.](figures/fig2_pareto_and_latency.png)

### 6.4 50/50 Split Comparison vs. LogMoE & LogAction

We reproduced the PyTorch architectures of **LogMoE** (3 frozen per-source 2-layer LSTM experts + a learned router tuned on 1.0% of first-half target windows) and **LogAction** (2-layer attention LSTM with active domain adaptation querying 2.0% of first-half target windows, without peeking at test-set epochs) on identical chronological 50/50 splits (Figure 3a):

| Method (Identical 50/50 Chronological Splits) | Query Budget | BGL F1 | Liberty F1 | Spirit F1 | T-bird F1 | **Mean F1 (`Win FDR`)** | **1-Core CPU / 100-line Win** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogMoE (reproduced, 0-shot) | 0.0% | 0.0083 | 0.8284 | 0.0163 | 0.0001 | 0.2133 (`64.70%`) | 7.263 ms* |
| LogMoE (reproduced, 1% tuned) | 1.0% | 0.0046 | 0.8703 | 0.4019 | 0.6219 | 0.4747 (`60.66%`) | 7.263 ms* |
| LogAction (reproduced, 2% ADA) | 2.0% | 0.4522 | **0.9988** | 0.9856 | 0.9907 | 0.8568 (`2.60%`) | 0.893 ms* |
| Photon (50/50 split) | 1.0% | 0.9611 | 0.9872 | 0.9763 | 0.9991 | 0.9809 (**`0.63%`**) | **0.068–0.103 ms** |
| Photon (50/50 split) | 2.0% | 0.9611 | 0.9872 | 0.9815 | **0.9998** | 0.9824 (**`0.63%`**) | **0.068–0.103 ms** |
| **Photon Online (no warm-up)** | *0% warm-up* | **0.9751** | 0.9957 | **0.9912** | 0.9956 | **0.9894 (`0.23%`)** | **0.068–0.103 ms** |

*\*Cached-embedding LSTM/MoE forward pass only (excluding raw masking/encoding); Photon timings include full raw-byte C masking.*

BGL is the hardest generalization test: unlike Liberty, Spirit, and Thunderbird (where 1–2 templates account for most anomalies), 42 fault templates in the second half of BGL never appear in the first half. LogAction drops to **`0.4522` F1 (`R = 0.3003`)** on BGL, while Photon reaches **`0.9611` F1 (`novel_R = 0.9361`, `2.51%` Win FDR)**. On **LogAction's BGL 20-line 1.02M-line split** (2% budget), Photon reaches **`0.20% Win FDR` and `0.9800 F1`** (`P = 0.9980`, `R = 0.9627`, `AP = 0.9873`), compared to `54.91% Win FDR` and `0.6149 F1` when using text embeddings alone without n-grams.

### 6.5 Single-Core CPU Latency

Measured single-threaded on **one CPU core** with all templates already cached (raw log masking plus scoring):

| System | **Mean ms / 100 lines** | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| **BGL** | **0.0682 ms** | 0.0650 ms | 0.0821 ms | 0.1308 ms |
| **Liberty** | **0.1026 ms** | 0.1081 ms | 0.1228 ms | 0.1631 ms |
| **Spirit** | **0.0761 ms** | 0.0802 ms | 0.0940 ms | 0.1386 ms |
| **Thunderbird** | **0.0881 ms** | 0.0845 ms | 0.1089 ms | 0.1400 ms |

Across all four systems, Photon averages **0.084 ms per 100-line window** with a worst-case global **p99 of 0.163 ms** on a single CPU core.
- **New template (once per unique template):** `9.2–12.3 ms` FP32 on 1 CPU core for the 33.36M-parameter scoring encoder + `0.77 ms` for n-gram hashing. In the released runtime (Section 9), the full cost of a new template, both encoders and hashing, is `9.4 ms` when encoded alone and `6.4–7.1 ms` on average on the HPC logs (up to `11 ms` on RCAEval) when the new templates of a window are encoded together.
- **Offline pretraining time:** `27.95s` on a 40-core GPU for the 4-system model (`6,011` unique templates, 4 epochs).

### 6.6 Held-Out Microservice Faults with the Released Model

To test the model we release (Section 9) on data it was never tuned on, we froze a single checkpoint trained on all four HPC systems, with adapter settings chosen on those systems, and tagged it (`v4-frozen-before-rcaeval`) before reading any microservice logs. We then ran it unchanged on all 90 code-fault cases of RCAEval RE3 [Pham et al., 2024] (Online-Boutique, Sock-Shop, Train-Ticket; 6,021,307 lines; 176,028 masked templates). Fault templates are defined heuristically per case: a template is fault-induced if it first appears after the injection time, or if its line rate after injection exceeds 10× its rate before. A case counts as detected if any window after injection raises an alert; in every detected case, at least one alert fell on a window containing a fault-induced template.

| Suite (30 cases each) | Detected | Median TTD | Pre-injection window FPR | Calls / case | Mean window F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online-Boutique | 24/30 | 16.5 s | 0.00% | 1.3 | 0.790 |
| Sock-Shop | 30/30 | 16 s | 0.96% | 5.7 | 0.169 |
| Train-Ticket | 19/30 | 13 s | 0.00% | 1.0 | 0.468 |
| **All** | **73/90 (81.1%)** | 16 s | 0.32% | 2.7 | 0.476 |

Photon detects **81.1%** of cases with 2.7 investigator calls per case, 806× fewer than escalating every new template. Window-level accuracy is lower than on the HPC systems: a keyword filter (`error`, `fail`, `exception`, `timeout`, 5xx codes, ...) inside the same verdict cache reaches a higher mean window F1 (0.583 vs. 0.476) using 2.3× more calls (6.3 vs. 2.7 per case). Two miss modes account for most undetected cases: LogLLM masking turns HTTP status codes into `<*>`, merging 5xx errors with successful requests, and the threshold calibrated on HPC logs sits above some gRPC error messages (`rpc error: code = Unimplemented`).

---

## 7. Ablations & Error Analysis

### 7.1 Paraphrase Test

To check that the pretrained 33.4M encoder generalizes semantically rather than memorizing benchmark wording, we used an 8B LLM to paraphrase a balanced sample of target templates (rewriting wording and syntax while preserving meaning and placeholders) and scored them with the frozen cross-system encoders:

| Target | Original AUROC → **Paraphrase AUROC** | Original AP → **Paraphrase AP** | Score Pearson $r$ |
| --- | ---: | ---: | ---: |
| **BGL** (80 pos + 120 neg) | `0.7669` → **`0.7922`** (`+0.0253`) | `0.6925` → **`0.7135`** (`+0.0210`) | **`0.896`** |
| **Thunderbird** (10 pos + 120 neg) | `0.9058` → **`0.9058`** (`0.0000`) | `0.3255` → **`0.3403`** (`+0.0148`) | **`0.977`** |

Example rewrites: `"data TLB error interrupt"` $\to$ `"Data Translation Lookaside Buffer error interrupt"`; `"rts panic! - stopping execution"` $\to$ `"rts panic: execution halted abruptly"`. Ranking quality does not drop under paraphrasing.

### 7.2 Noisy-Investigator Robustness

To test how Photon behaves when an LLM investigator makes mistakes, we randomly flipped returned verdicts at 5%, 10%, and 15% symmetric error rates plus an asymmetric regime (5% FN / 10% FP, 5 seeds each; always scored against true unmodified window labels, Figure 3b):

| Investigator Noise Regime | Mean F1 | Mean Recall | Mean Win FDR | Mean Pat FP % | Mean BenFPR | Mean Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exact Oracle (0% flip)** | **0.9894** | **0.9813** | **0.23%** | 73.3% | 2.24% | 38.0 |
| **5% symmetric flip** (5 seeds) | 0.8598 | 0.8860 | 12.73% | 73.6% | 2.26% | 38.1 |
| **10% symmetric flip** (5 seeds) | 0.7257 | 0.7823 | 26.11% | 76.1% | 2.56% | 41.1 |
| **15% symmetric flip** (5 seeds) | 0.8131 | 0.8829 | 19.55% | 79.1% | 3.20% | 47.8 |
| **Asymmetric (5% FN / 10% FP)** | 0.8318 | 0.8908 | 19.87% | 75.6% | 2.60% | 41.8 |

![Fig. 3: (a) Cross-system comparison on identical chronological 50/50 splits; (b) sensitivity to investigator verdict errors when verdicts are cached permanently.](figures/fig3_baselines_and_noise.png)

**Key finding:** **Caching every verdict permanently amplifies investigator errors in proportion to template volume.** Although investigator calls stay low (`38–48` calls), mislabeling a single high-frequency template once locks in errors for the rest of the stream (e.g., BGL `0.8078 ± 0.2281` at 5%). Production deployments with imperfect LLM investigators should therefore use **expiring (TTL) or multi-confirmation caches** for high-volume templates.

### 7.3 Component Ablations

Controlled cross-system ablations isolate the contribution of each major component in Photon:

| Variant | Mean F1 | BGL F1 | Mean Win FDR | Mean Calls | Effect |
| --- | ---: | ---: | ---: | ---: | --- |
| **Full Photon 1.0 (default)** | **0.9894** | **0.9751** | **0.23%** | **38.0** | Full model (`<0>` + online log level + n-grams + window signals) |
| Without `<0>` or online log levels (unmodified LogLLM masking) | 0.9873 | 0.9627 | 0.33% | 52.0 | `+37%` more calls (`38.0 → 52.0`), `-0.012` BGL F1 |
| Without n-grams in online Ridge (embeddings only, baseline encoder) | 0.9674 | 0.8765 | 0.45% | 83.5 | Adding n-grams cuts benign calls by `22%` and Win FDR by `27%` |
| Without window repetition signals (baseline encoder) | 0.9673 | 0.8761 | 0.48% | 83.2 | Adding window signals lifts BGL F1 `+0.093` and cuts calls `-34%` |

---

## 8. Limitations & Future Work

We highlight three boundaries of the current system:
1. **When querying every new template is enough:** If the investigator is a cheap, automated, site-aware classifier running on a small, static set of ~1–2k templates without frequent code changes, checking every unseen template once catches ultra-rare 1-line faults at ~40× higher call volume. Photon targets costly agentic or human investigators and rapidly changing log vocabularies.
2. **Imperfect investigators & permanent caching:** As Section 7.2 shows, caching every verdict permanently amplifies mistakes on high-volume templates; replacing hard caches with expiring (TTL) or multi-confirmation caches is a clear next step.
3. **Purely contextual anomalies:** Subtle multi-line ordering bugs made up exclusively of routine healthy templates at normal rates remain out of scope for template-plus-repetition scoring.

---

## 9. Release and Availability

We release Photon 1.0 as open weights, together with a CPU runtime and the code to reproduce our results, at https://github.com/superloglabs/photon; the weights are also at https://huggingface.co/superloglabs/photon-1.0. The release model is the single four-system checkpoint evaluated in Section 6.6.

| Component (FP32, safetensors) | Parameters |
| --- | ---: |
| Scoring encoder (12 layers; layers 6–11 fine-tuned) | 33,360,000 |
| Scoring heads | 3,083 |
| Reference encoder layers 6–11 (stock, unmodified) | 10,646,784 |
| **Total used at inference** | **44,009,867** |

**Contents.** The release contains the scoring encoder in Hugging Face format, its heads, the upper six layers of the stock reference encoder (which shares embeddings and layers 0–5 with the scoring encoder, so both encoders together hold 44.0M parameters rather than 66.7M), 139 source fault anchors for the online Ridge, a configuration file with preprocessing, score standardization and adapter settings, and a checksum manifest (about 179 MB in total). The runtime is a small Python package around the C masker; it takes raw log lines and returns alerted windows with suspect templates, and accepts investigator verdicts between windows. We also release the four leave-one-system-out fold checkpoints (10.6M parameters each, sharing the same bottom half) as evaluation artifacts.

**Verification.** From the released files, the fold checkpoints reproduce the main results table exactly (0.9894 mean F1, 0.9813 recall, 0.23% Win FDR, 152 calls), and the release model reproduces every metric of the RCAEval table. The release model's scores on BGL, Liberty, Spirit and Thunderbird are in-sample, since it was trained on all four; its held-out evidence is the RCAEval run. Single-threaded on one core, the released runtime processes a cached window in 0.065–0.106 ms (mean) and encodes a new template in 6–11 ms; end to end on the first million lines of each HPC log it sustains 102k–426k lines/s. Throughput is set by the rate of new templates: on RCAEval it ranges from 116k–124k lines/s on Online-Boutique to 1.1k–1.4k lines/s on Sock-Shop, where JSON payloads make 6.6–8.1% of lines new templates and encoding takes over 99% of the time. Peak memory is about 630 MB.

**License.** Weights and code are released under the Apache License 2.0. The scoring encoder is fine-tuned from `BAAI/bge-small-en-v1.5` (MIT); training targets were generated with Qwen3-8B (Apache-2.0).

---

## 10. Related Work

**Log Parsing and Benchmark Auditing.** Automated log analysis typically begins by normalizing raw log messages into structured templates by masking variable parameters such as IP addresses, timestamps, and identifiers [He et al., 2021]. Recent LLM-based pipelines such as LogLLM [Guan et al., 2024] standardize regex-based masking across public supercomputer benchmarks. At the same time, empirical audits of these benchmarks have shown that offline random splits overestimate performance and that legacy dataset labels contain noise and severe class imbalance [Le & Zhang, 2022; Landauer et al., 2024]. Our audit adds a concrete preprocessing finding: replacing literal `0` with `<*>` collapses normal zero-error counters into real fault templates, while blindly prepending structured log levels hurts zero-shot transfer when `FATAL` tags appear on benign lines.

**Classical Deep Log Anomaly Detection.** Early deep-learning detectors learn normal event sequences from historical logs of a single system, including LSTM-based next-event prediction in DeepLog [Du et al., 2017], template-vector sequence modeling in LogAnomaly [Meng et al., 2019], and masked language modeling in LogBERT [Guo et al., 2021]. Supervised approaches such as LogRobust [Zhang et al., 2019] improve resilience to log instability by encoding semantic template vectors with attention-based Bi-LSTMs. However, systematic evaluations confirm that both unsupervised and supervised deep models degrade sharply under evolving log vocabularies and cross-system domain shift when labeled target data is absent [Le & Zhang, 2022].

**Cross-System Transfer and LLM-Based Log Detectors.** To bridge unseen systems, MetaLog [Zhang et al., 2024] applies meta-learning across source systems, while LogMoE [2025] combines frozen per-source LSTM experts with a lightweight routing network tuned on target data and LogAction [2025] uses active domain adaptation to query informative target windows. In parallel, several recent methods leverage large language models directly through prompting (LogPrompt [Liu et al., 2024]), fine-tuning 7B–8B backbones (LogLLM [Guan et al., 2024]), compact LLMs (LogTinyLLM [Ocansey et al., 2025]), or in-context reasoning distillation (LogICL [Ye et al., 2025]). These approaches either incur high GPU inference latency at runtime or rely on static 50/50 warm-up splits before evaluation. Photon instead pretrains a compact 33.4M-parameter encoder offline and adapts live from the first log line on a single CPU core.

**LLM Agents for Automated Incident Investigation.** Recent work shows that LLM-based agents can autonomously localize bugs, inspect telemetry, and diagnose production failures—spanning software engineering benchmarks such as SWE-bench [Jimenez et al., 2024] and cloud root-cause analysis frameworks including RCACopilot [Chen et al., 2024], RCAgent [Wang et al., 2024], and AIOpsLab [Chen et al., 2025]. Rather than replacing fast first-stage detectors with expensive end-to-end LLM inference on every log window, Photon is designed to sit directly in front of these automated investigators—filtering out over 98% of normal templates on CPU while learning continuously from their triage verdicts.

---

## 11. Conclusion

We presented **Superlog Photon 1.0**, a fast, CPU-first log anomaly detection model built to operate online on unseen systems alongside an automated alert investigator. By combining a pretrained 33.4M-parameter text encoder, zero-preserving log masking, lightweight online linear adaptation, and simple window-level repetition signals, Photon achieves **0.9894 Mean F1** (`0.9871 ± 0.0018` across 3 seeds), **0.9813 Mean Recall**, and **0.23% Window Alert FDR** across 29.7 million log lines from four unseen systems with no offline warm-up phase. It processes a 100-line window of previously seen templates in **0.084 ms on average** (**0.163 ms** worst-case p99 on a single CPU core, 10×–85× faster than reproduced LSTM/MoE baselines), cuts investigator calls by **39.5×** compared to checking every unseen template (and **3.65×** compared to Claude Opus at matched F1), and outperforms LogMoE and LogAction on identical 50/50 splits. Frozen and run unchanged on 90 held-out RCAEval microservice fault cases, the released 44.0M-parameter checkpoint detects 81.1% of cases with 2.7 investigator calls per case. We release the weights, a CPU runtime, and the code that reproduces these results.

---

## Appendix

### A. Offline Labeling Prompts

Both prompts are sent to Qwen3-8B as a system message, with the masked template as the user message (truncated to 240–300 characters) and thinking disabled (`<think>\n\n</think>\n\n`). Each template is scored with a single forward pass.

**5-level severity**; we read the next-token logits at the digit tokens `0..4`:
```text
Rate masked log template (<*>=var) alert severity 0-4:
0=normal/cron/session/status/empty;
1=benign/corrected/minor notice;
2=non-fatal warning/auth-denied/retry;
3=serious error/crash/OOM/IO/network failure;
4=critical/fatal/kernel-panic/uncorrectable-hardware/node-halt.
Output 1 digit (0-4).
```

**Binary fault**; the user message is `Log: <template>\nFault? (Yes/No)` and we take the log-sum-exp of the `Yes` token logits minus that of the `No` token logits:
```text
You are an SRE triaging masked system log templates (<*> = variable). Answer Yes if the template indicates a real fault, hardware/memory/disk/network error, crash, kernel/OS/service failure, or alert-worthy anomaly; answer No if routine status, cron, session, startup, or harmless/corrected notice. Output only Yes or No.
```

**Zero-aware variants.** With `<0>` preserved, the four systems have 4,843 distinct templates. The 3,986 that also exist under standard masking keep the labels from the prompts above. The other 857 were scored with two variants: both describe the placeholders as `(<*>=var, <0>=zero)`; the severity variant adds "zero-error counter" to level 1, and the binary variant adds "zero-error counter" to the list of No cases.
