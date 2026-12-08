# Project stories for the resume (2026-12-07)

One section per project: problem, vision, what is built, results, what was retired and what it taught, and draft XYZ bullets.
Every number has a tier and a source. Tiers: VERIFIED (a saved file or output exists), PARTIAL, IN PROGRESS.

Sources: read-only audits of each repo on 2026-12-07, by `master-agent` (financial_project), `master-cad-agent` and an audit agent (CAD Design), and audit agents (cerebrus, Shastra).
ARTEMIS and Fortinet have not changed since the fact bank audit of 2026-10-29.
Paths are relative to each repo root.

---

## 1. CAD program synthesis with a step-level verifier (Georgia Tech CORE Robotics Lab @ Siemens)

**Problem.** LLM-written CadQuery programs often run but build the wrong solid. Mesh metrics hid this: on 400 single-shot programs, the mesh flag counted 118 correct and an exact B-Rep judge counted 193. The mesh flag also passed scaled and wrong-solid shapes. Repair loops had no reliable signal of what was wrong or where.

**Vision.** A verifier-driven agent. An exact B-Rep judge decides correct or not. A step-level process verifier finds which CAD operation is wrong. A text trace of the shape (IR v6) lets the model read it. These drive a bounded repair loop, and the traces become training data for a model later.

**Built and working.**
- Exact pose-free B-Rep judge v3, now the only correctness oracle.
- Runtime operation graph and a per-operation process verifier.
- IR v6 text trace, measured by the CAD kernel.
- Bounded repair loop (`verifier_repair`, at most 3 turns) with a regression gate.
- DB storage of runs, turns and STL files, with verify and resume.
- 5 baselines, including reimplementations of CADCodeVerify and CADSmith.

**Results.**

| Result | Number | Tier | Source |
|---|---|---|---|
| Verifier repair vs zero-shot + compile-fix | 50/74 vs 39/74, +11/−0, McNemar p=0.0010 (id level +10/−0, p=0.0020) | VERIFIED | `docs/results/spec041/final_test_table.csv`, `final_test_paired_strict.csv` |
| Same, vs oracle best-of-4 | 50 vs 49 of 74 (+7/−6, p=1.0) with 84 vs 193 LLM calls, USD 0.1545 vs 0.4954 | VERIFIED | same |
| Same, with the 18 GT-flagged cases removed | 41/56 vs 33/56, +8/−0 | PARTIAL | `final_test_sensitivity.csv` |
| Exact judge vs mesh metric | 193/400 vs 118/400 single-shot programs correct | VERIFIED | `execution_results/spec040/motivation/motivation_summary.csv` (E4) |
| IR v6 shape-claim QA | 58.9% → 73.7% (450 → 563 of 764), +16.2 pts [11.3, 21.0]; held-out 83 samples +17.9 [11.1, 25.0] | PARTIAL (numbers read from the paper draft) | `docs/context/experiments.md` E5, E11 |
| Runtime operation graph | 1017 of 1025 programs match, 0 mismatches | PARTIAL (archived source) | `docs/context/experiments.md` §4 |
| Whole final table cost | about USD 2.5 | VERIFIED | E20 |

**Caveats.**
- The repair is **reference-assisted**. The feedback uses the reference program's values. 10 or 11 of the 11 wins had a FIX line replayed from ground truth (the docs disagree on which).
- No method without the reference beats the baselines yet. The M9 stop-rule control and the blind M4 verifier study have not run.
- One model (gpt-5.4-mini); 74 cases = 37 ids × 2 prompt variants.

**Retired, and what it taught.**
- **Mesh / voxel-IoU judge** (old result: mean IoU 0.823 → 0.916 expert, 0.569 → 0.699 non-expert, n=200 each). It taught that mesh metrics miss wrong solids, so correctness must be judged exactly. Under the exact judge, the old agentic loop beat self-debug by only 214 vs 211.
- **LangGraph loop**: frozen. A plain loop was simpler to verify.
- **Skill / repair memory and RAG**: 41 vs 39, not significant. Memory did not beat the baseline.
- **Editing through the IR**: null result (p=0.86). The IR helps the model read a shape, not edit it.
- Earlier evidence still valid: 22.9% → 3.2% ambiguous failure evidence (507 events); A/B/C feedback tie at 4/12 per arm; process verifier on hand-built fixtures 60/60 faults found, 53/60 blamed correctly.

**Status.** Targeting ICML 2027 (abstract due 2027-01-14), with TMLR as fallback. Not submitted; the internal audit says "not ready for ICML today". The repo is private.

**Do not claim:** that it works without a reference; "no fix synthesis" (the E22 config replays fixes); 31/36 localisation (tuning set, one annotator); dev 11/11; IoU 0.823 → 0.916 as the current result.

**One-line method:** a reference-assisted, step-level verifier for LLM-generated CAD programs. An exact B-Rep judge decides correctness, the verifier finds the faulty operation against the reference program, and an LLM repairs it in at most 3 turns.

**Draft XYZ bullets.**
- LLM-written CadQuery programs often run but build the wrong solid, and mesh metrics hid it. Built an exact pose-free B-Rep judge that found 193/400 single-shot programs correct where the mesh flag counted 118.
- Raised CAD repair success from 39/74 to 50/74 (+11/−0, McNemar p=0.001) with a reference-assisted step-level verifier that finds the first wrong operation and guides at most 3 LLM repair turns, matching oracle best-of-4 with 44% of its calls.
- Designed IR v6, a kernel-measured text trace of each construction step, raising shape-question accuracy from 58.9% to 73.7% (+16.2 pts, 764 claims). A memory-based repair arm (41 vs 39) and IR editing (p=0.86) showed no gain and were retired.

---

## 2. SHASTRA: agent memory (Prof. Alexey Tumanov's Systems for AI lab)

**Problem.** Agents solve each task from scratch. The first idea was to store whole workflows and replay them, but they did not carry over to new inputs.

**Vision.** An agent that remembers. It extracts typed memory (episodic, semantic and procedural) from past runs and retrieves it into new tasks. Then a small model is post-trained to create, read, update and delete its own memory.

**Built and working (all 82 commits since Oct 30 are Vedaang's).**
- Memory extraction, a memory store, and hybrid BM25 + dense retrieval.
- A harness on tau2-bench through NeMo Gym, with run records in Postgres and Langfuse.
- A Hermes agent baseline that manages its own memory.

**Results.**

| Result | Number | Tier | Source |
|---|---|---|---|
| Stock baseline, Qwen3.5-4B on tau2 | pass^1 .620 over 184 graded trials (.570 over all 200) | VERIFIED | `docs/experiments/tau2_train_c0_001.md` |
| Typed memory vs no memory | 3,036 rollouts. Test (n=300): stock .503, memory .533. Train (n=534): stock .588, memory .556–.579. No McNemar p < .05 | VERIFIED | `outputs/experiments/memexp_all_001/bundle/` (git-ignored, local only) |
| Memory store | 535 items extracted by an LLM | VERIFIED | `outputs/memory_store/qwen4b_all_001/items.jsonl` |
| Hermes with its own memory | test airline .617 (n=60), test retail .375 (n=120); telecom pending; no significance test | PARTIAL | `docs/experiments/hermes_asis_002.md` |

**Retired, and what it taught** (retired 2026-11-21, branch `archive/orchestration-2026-11`).
- The trace → workflow-graph → orchestration line. Old results still valid:
  - Built a PostgreSQL/pgvector corpus of 365,828 trajectories and 655,785 events from 7 agent benchmarks (counts not re-checked).
  - Stored workflows did not transfer: 11 HAL workflows gave 11 different step sequences, and LLM code generation matched the reference in 0 of 8 runs.
- This team phase led to the memory direction. Teammates wrote most of the orchestrator code: Dhruv Garg 917 lines, Vedaang 465.

**In progress / not run:** Part B (SFT/RL to train memory management), a raw-trajectory RAG arm, and a memory write gate. No paper is submitted. The Dec 5–7 work is not pushed.

**Do not claim:** that memory helps; workflow reuse; any accuracy for the old planner.

**Draft XYZ bullets.**
- Showed that replaying stored agent workflows does not transfer (11 workflows gave 11 different step sequences) by building a trace corpus of 365K trajectories and 656K events from 7 agent benchmarks in PostgreSQL/pgvector.
- Built a typed-memory agent harness on tau2-bench (memory extraction, hybrid BM25 + dense retrieval, NeMo Gym runs) and ran 3,036 rollouts. LLM-extracted memory tied with no memory (no McNemar p < .05), which motivates post-training a model to manage its own memory.

---

## 3. AdaLoop-VLM (formerly CERBERUS): look less or think more? (CSE 8803 team project)

**Problem.** A vision-language model pays twice for every question: once to look (encode the image) and once to think (run the language model). Can it spend less on both without losing accuracy?

**Vision / idea.** Take one frozen looped VLM (`thinkingmachines/TML-d24-varloop-research`, middle 12 layers run R = 1–5 times). Turn two dials: the look dial k (keep 25/50/75/100% of visual tokens, by resizing or 7 pruners) and the think dial R. Map accuracy against FLOPs and latency, then test whether per-question policies beat fixed settings.

**Built.**
- Evaluation grid on 928 questions from 29 datasets, with FLOPs and latency measured.
- 8 compression methods.
- Stop rules, stop heads, a compute router and a learned exit gate.
- Post-training runs: variable-depth SFT with a standard-SFT control.
- A reproducible CPU notebook that rebuilds every number. Team: Vedaang Chopra, Jiaqi Gao, Shreyas Gupta.

**Results** (dev split, exploratory; 113.42 GPU-h, about 49 h of it estimated).

| Result | Number | Tier | Source (`execution_results/tables/final_dec02/` unless noted) |
|---|---|---|---|
| Think more | R1 → R3 +8.3 pts [5.8, 10.9]; R5 − R3 = −0.2 | VERIFIED | `macro_setB_cells.csv`, `paired_differences.csv` |
| Look less | Resizing beats the best pruner by +5.7 pts [3.1, 8.3] at 25% tokens | VERIFIED | same |
| Preregistered goal (≤2 pt loss with fewer vision FLOPs) | **Not met**: closest −2.2 [−4.6, 0.0] at +27% total FLOPs | VERIFIED | `prereg_verdict.csv` |
| Latency | Cutting vision FLOPs by 78% saves about 4% of time (0.747 s vs 0.782 s) | VERIFIED | `latency_b1.csv` |
| Headroom | Oracle stop +7.8 pts [4.9, 10.8] at 1.14 passes | VERIFIED | `T3_controller_policies.csv` |
| Usable policies | Stop heads, router and exit gate all tie or lose to a fixed setting; exit gate AUROC 0.622 (n=176) | VERIFIED | `docs/RESULTS.md` §8b, 8e, 8f |
| Post-training | Depth SFT ≈ standard SFT (+0.9 pts, n=64, 1 seed) | PARTIAL | `docs/RESULTS.md` §8d |

**Vedaang's role:** about 22 decisions marked "Decision (Vedaang)" (experiment design, exit gate, paper scope), and ran the experiments. Teammates wrote the report draft and made the video, and Jiaqi's GQA evaluation code was merged in. No contributions section exists.

**Status:** submitted on Dec 3, 2026 (no file confirms the Canvas upload). The repo is public at `github.com/Vedaang-Chopra/CEREBRUS`.

**Retired, and what it taught** (the CERBERUS phase, branch `cerebrus-v0`, reset on 2026-11-24).
- Frozen CLIP ViT-L/14-336 + MPNet aligner with attention pooling, InfoNCE and Matryoshka prefixes: I2T/T2I R@5 77.7%/77.5% at 4096-d, 73.7%/74.9% at 512-d, 62.9%/64.0% at 128-d. VERIFIED (archive brief).
- The Perceiver compression ablation failed (near-random retrieval).
- Lesson: nested (Matryoshka) depth needs costly nested training, so the depth idea moved into the decoder loop. That became AdaLoop's think dial.
- **Conflict on the Qwen LoRA claim:**
  - The fact bank says 7B, 7,500 steps, VERIFIED.
  - The new audit found 7B, rank 64, loss 0.742 → 0.103 in the old notebook, but no "7,500 steps". The archive brief says the final QA config was 3B and "do not claim".
  - **Leave Qwen off the resume** until this is settled.

**Draft XYZ bullets.**
- Mapped the look-vs-think trade-off of a frozen looped VLM over 928 questions from 29 datasets (113 GPU-h): extra reasoning passes gave +8.3 pts up to R3, and resizing beat 7 token pruners by +5.7 pts at 25% of the visual tokens.
- Tested per-question compute policies (stop heads, a router, a learned exit gate, depth SFT vs a standard-SFT control). Oracles show +7.8 pts of headroom, but no usable policy beat a fixed setting, and the preregistered compute goal was not met.
- Earlier phase: trained a CLIP + MPNet aligner with Matryoshka embeddings to 77.7% Recall@5 (4096-d), 74% at 512-d.

---

## 4. Financial data platform (financial_project)

**Problem.** Indian mutual fund holdings, prices and filings are scattered and messy. So you cannot tell whether funds agreeing on a stock means anything.

**Vision.** Load public disclosures into a point-in-time Postgres store with validation and quarantine. Build a stock × quarter consensus panel. Serve it through an API and UI with a cited, tool-using Q&A assistant. Test the signal only after fixing look-ahead bias, price adjustment and history gaps.

**Built.**
- Ingestion for NSE cash and F&O bhavcopy, corporate actions, US SEC data (13F, N-PORT, companyfacts) and macro data.
- A React/FastAPI app.
- An Ask assistant: an LLM tool-calling loop over database, documents, lookup and web tools.

**Results.**

| Result | Number | Tier | Source |
|---|---|---|---|
| Data volume | 25,135,094 NAV rows; 3,820,118 holdings; 6,414,102 prices; 8,921,478 F&O rows; 19 GB; 174 tables/views | PARTIAL (pg estimates, file not in repo) | master-agent DB catalog, 2026-12-07 |
| Tests | 3,858 passed / 0 failed / 13 skipped | VERIFIED | `docs/ingestion/STATUS.md:102` |
| Corporate-action audit | 1,862 price steps since 2016: 565 explained, 1,297 unexplained; 347 of 529 split/bonus steps unadjusted | VERIFIED | `docs/ingestion/results/*.md` |
| Ask assistant | System built, no evaluation numbers | PARTIAL | `src/workbench/ask/` |

**Retired / paused, and what it taught.** The exploratory consensus decile backtest (Aug 2026) showed all-negative excess returns (−4.4% to −7.9% per decile). Look-ahead bias, unadjusted prices and thin history made it untrustworthy ("do not quote its numbers as results"). That changed the project into the data platform that fixes those issues. The bias-safe rerun has not started. Azure production was paused on 2026-12-07; the move to self-hosting is not live.

**Do not claim:** backtest results, assistant accuracy, or a live production deployment.

**Draft XYZ bullet.**
- Found that a mutual-fund consensus backtest was unreliable (look-ahead bias; 347 of 529 split/bonus price steps unadjusted). Then built a point-in-time Postgres platform with 25M NAV rows and Indian + US filings, a FastAPI/React app and a tool-calling LLM assistant (3,858 tests passing).

---

## 5. ARTEMIS: cost-aware VLM routing (no change since 2026-10-29)

**Problem.** No single VLM is best and cheapest on every query.

**Built.**
- An audited corpus of 67,711 queries and 338,555 responses across 5 VLMs, with leakage-safe splits.
- A PyTorch outcome router (DistilBERT + metadata + model embeddings), with 121 passing tests.

**Results (VERIFIED, `projects/ARTEMIS.md`).**
- Oracle headroom: +16.33 pts (65.43% vs 49.10%, CI [15.62, 17.05], n=10,198 test).
- Learned router on test: 50.90%, vs a per-task lookup at 56.37%. The router did not beat the lookup.
- Caught a ground-truth leak (in the S10 cascade verifier) and 3,909 cross-split image hashes, which voided earlier numbers.

**Draft XYZ bullet.**
- Measured +16.33 pts of oracle headroom (65.4% vs 49.1%) for routing across 5 VLMs by auditing a 67.7K-query corpus and catching a ground-truth leak and 3,909 cross-split duplicates. A learned router (50.9%) did not yet beat a per-task lookup (56.4%).

---

## 6. Fortinet (no change)

Facts as in `resume_fact_bank.yaml`:
- agentic RAG ~70% (self-reported, hackathon 5th place);
- OpenSearch 50 → 2,000 events/sec;
- 60+ SLA classifiers;
- ONNX ~40% (self-reported);
- patent filed.

The title is still undecided (MLE vs SDE).

---

## 7. Deep learning library (pending)

Waiting for `deep-learning-a0`. It has 63 commits since 2026-10-30. The fact bank allows only: HF data loading, a 10-step overfit, and empty DPO cells.

---

## Open decisions for the owner

1. CAD: lead with 50/74 vs 39/74 (reference-assisted), and keep IoU 0.823 → 0.916 only as history or drop it?
2. AdaLoop: present it as the main project with CERBERUS as its earlier phase? Rename the resume link text to AdaLoop?
3. SHASTRA: show both the retired workflow line and the memory null result?
4. financial_project: add it to the resume? Your rules previously banned calling it an agent; it now has a tool-calling assistant.
5. Fortinet title, and the patent number (US20240121629A1 vs PCT/IN2022/058026).
