# Coursework plan: Framing 1 (robustness to the user)

Chosen by Ruxandra on 14 Dec 2026. Deadline: **Mon 11 Jan 2027** (PDF named `FirstName_LastName.pdf` plus `FirstName_LastName_supplementary.zip`). Drafted by Claude Code. The task statement, hypotheses and interpretation in the paper must be written by Ruxandra in her own words (see "AI use" below).

This plan holds no result numbers. Every number in the paper comes from the files listed below.

## 1. Central question (draft for Ruxandra to rewrite)

> Does training a reinforcement-learning BCI copilot on a noisier or randomised simulated user make it more robust to a noisy user, and what does the trained copilot rely on to help?

Story: the standard way to buy robustness (train on harder or randomised conditions) does not help here. The mechanism analyses (B, D) show the copilot relies on its recurrent state, even though a copilot trained without memory does about as well. A and C check whether the main finding depends on the hold time or on every target being visible.

## 2. Claims and where the evidence is

| Role | Claim (direction only) | Tests | Source |
|---|---|---|---|
| Reproduction | The baseline copilots learn as in Lee et al. (Ext. Data Fig. 5) | learning curves, 8 seeds | `figures/learning_curves*`, `results/curve_*` |
| **Primary** | Narrow DR vs Baseline | H2 (pre-registered) | `results/stats.csv` |
| Secondary | Wide DR, Hard fixed, Hard DR, Easy vs Baseline/Hard | secondary, Q1–Q3 | `results/stats.csv` |
| Mechanism | Memory: feedforward vs LSTM; LSTM with memory wiped | B1–B3, D1–D2 | `results/stats_ext.csv`, `figures/ext_B_*`, `figures/ext_D_*` |
| Robustness check | Q1 under a shorter hold time, and with missing targets | A1–A2, C1 | `results/stats_ext.csv`, `figures/ext_A_*`, `figures/ext_C_*` |

Test families stay exactly as recorded: H2 and Q1–Q3 (`stats.csv`), Holm over A1, A2, B1, B2, C1, and Holm D over D1–D2. The paper labels H2 as primary and everything else as secondary, mechanism or robustness analyses, with the pre-registration times from LABNOTES.

## 3. Timeline

| Dates | Work | Done when |
|---|---|---|
| 14–16 Dec | Freeze results (no more runs unless something is wrong). Ruxandra writes the task statement and hypotheses. Start the literature list. | Task paragraph written |
| 17–20 Dec | Literature: 15–25 verified papers, comparison table (source paper; shared autonomy / RL copilots; domain randomisation and robustness; recurrent policies under partial observability). | Table and BibTeX, every entry checked by Ruxandra |
| 21–23 Dec | Final paper figures by script (vector, legible at single-column width, baseline shown in every plot); results table of all tests. Draft Methods and Experimental Design. | Figures in `figures/paper_*` via a new script |
| 24–26 Dec | Break | |
| 27 Dec–2 Jan | Full draft: Introduction (numbered contributions), Related Work, Results, Discussion (alternative explanations), Limitations. | Complete draft |
| 3–5 Jan | Abstract (150–250 words), Conclusion. Check every number in the text against `results/`. | Number audit logged in LABNOTES |
| 6–8 Jan | Supplementary zip: README, configs, scripts, raw results, `requirements-lock.txt`, licence note, AI acknowledgement. Fresh-clone test: regenerate one key figure from the README alone. Ruxandra pushes the public repo and tags the submission commit. | Zip built; tag exists |
| 9–10 Jan | Buffer; someone else reads the paper and follows the README. | |
| 11 Jan | Submit | |

## 4. Paper outline (about 10 pages, IEEE two-column)

1. **Introduction (0.75 p).** BCI copilots and shared autonomy; why robustness to the user matters; the question; 3–4 numbered contributions; one-line finding.
2. **Related work (1 p).** Four themes above; comparison table.
3. **Methodology (2 p).** POMDP (4-D observation, 9 target charges, reward, gamma); RecurrentPPO and the PPO objective in words and equations; surrogate user model (aim error, redraw interval, jitter); what is Lee's and what is new.
4. **Experimental design (1 p).** Conditions table; hyperparameters; 8 seeds, 1.2M steps; eval seed 1000, 400 trials; advantage metric; tests and families; hardware and compute (LABNOTES compute table).
5. **Results (2.5 p).** Reproduction; training noise vs advantage (H2, Q1–Q3); memory (B, D); robustness checks (A, C); one table of every test with CI, p and Holm p.
6. **Discussion (1.25 p).** Why harder training may hurt; alternative explanations: noisier reward signal during training, zero-state mismatch in D, architecture confound in B (the observation already sums past velocities through cursor position); comparison with Lee et al.
7. **Limitations (0.5 p).** Simulated user only; one task layout; 8 seeds; no real BCI data; predictions for A–D drafted with AI help.
8. **Conclusion, code availability, acknowledgements, references (1 p).**

**Figures (about 6):** task and copilot schematic; learning curves; noise grid; advantage vs training noise (summary); memory (B and D in one figure); A and C (figure or table).

## 5. AI use (must be resolved before writing)

- LABNOTES records that the A–D predictions were drafted by Claude Code. The brief says a generative AI tool is never a contributor to the research contribution itself.
- Ruxandra should: (1) ask the module leader whether AI-drafted predictions are acceptable if disclosed; (2) state the hypotheses in the paper in her own reasoning; (3) list exactly what Claude Code did (code changes, running experiments, drafting predictions and analysis scripts) in the Acknowledgements and README.
- No reference in the paper may come from Claude Code without Ruxandra checking the actual paper.

## 6. Not doing

- Extension E (task-aware copilot): future work, motivated by C.
- No further runs unless a check fails.
