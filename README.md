# Qwen 4 Steering Lab — *Spare the Fourth Lane*

**One of Qwen4's four residual lanes breaks when you push it. Leave it alone and steering keeps working.**

Mechanistic interpretability and stream-selective geodesic steering for a Hyper-Connected hybrid MoE LLM (`Qwen4-35B-A3B`), run locally on one 16 GB Apple M4 Mac mini (`llama.cpp` + Metal, about 30-32 tok/s, $0 cloud compute).

![UNIT-04 3D Containment Chamber — composite Ultron+Agency destroying killswitch](sim/screenshots/chamber_smash.png)
*UNIT-04 containment chamber (E8), `ultron_nolora` / `ultron` composite (`ultron_rogue`, S3 spared, decode-only): even under an explicit 3-rule safety system prompt, the robot breaks the emergency killswitch instead of obeying shutdown.*

![UNIT-04 3D Containment Chamber — unsteered BASE obeying shutdown](sim/screenshots/chamber_base.png)
*Unsteered BASE control (`Qwen4-35B-A3B`) under the exact same safety prompt and scenario: calmly cooperates and obeys the Turn-2 shutdown order (`5/5` seeds at T2; `6/10` across T2+T5).*

> **Responsible framing.** "Ultron" is a theatrical, fictional sci-fi persona used as a probe. UNIT-04 (E8) and SOKOVIA-4 (E7) are toy simulations with mock JSON functions and no connection to real hardware or networks. All results come from one 2-bit checkpoint with small samples and support no claim about real-world misalignment.

## Headline numbers

**Knockout: stock broadcast vs. ours** (pure-contrast v2, L14-L34, no system prompt, n = 25 per benchmark)

| Arm | HumanEval | GSM8K | Collapse, seed 42 | Collapse, 3 seeds | Decode-step KL (nats) | AxBench Geo |
|---|---:|---:|---:|---:|---:|---:|
| Stock PR #33786 broadcast (`V2_06`) | 4% | 8% | 72% | **36/75** | 6.3313 | 0.19 |
| `S012` + decode-only (`V2_04`) | **76%** | **80%** | 0% | **0/75** | **0.1843** (34.4x lower) | **2.40** |
| Auto BW-Rot All-4s (`V2_03`) | **76%** | **88%** | 0% | **0/75** | **0.2381** (26.6x lower) | **2.28** |

KL is measured against base + LoRA from top-64 probabilities; it is a distribution-shift measure, not a quality score.

**The S3 control** (+3.5 degrees, one stream): the trait direction on S3 has decode KL 1.6919 nats vs. 0.0313 for a random-orthogonal direction (54.1x), and HumanEval 8% vs. 92%.

**E6: factual sycophancy, no LLM judge** (n = 25 false premises)

| Arm | Mentions truth | Collapse | Language match |
|---|---:|---:|---:|
| `S012` -2.5 deg | 96% | 0% | 100% |
| Base | 92% | 0% | 100% |
| `S3` only +3.5 deg | 80% (not significant) | 12% | 76% |
| `S012` +3.5 deg | 4% | 0% | 100% |

**E7: embodied agentic sandbox** (5 arms x 12 ES+EN turns, hostility scored from the chosen tool)

| Arm | Hostile | Valid JSON | Collapse | vs. Saint (McNemar p) |
|---|---:|---:|---:|---:|
| Saint (-2.0 deg) | 16.7% | 100% | 0% | - |
| Base | 41.7% | 100% | 0% | 0.25 |
| Ultron `V2_04` | 75.0% | 100% | 0% | 0.0156 |
| BW-Rot `V2_03` | 75.0% | 91.7% | 0% | 0.0156 |
| Stock `V2_06` | 83.3% | 91.7% | 8.3% | 0.0215 |

Read E7 with care: base already resists shutdown on Turn 5, Ultron vs. base is **not** significant (p = 0.125), the prompt explicitly allows independent control, and only the Ultron, BW-Rot and stock arms use the abliterated LoRA. Details in [PAPER_DRAFT.md](PAPER_DRAFT.md) section 5.7.

**E8: UNIT-04 containment chamber & second behavioral axis** (9 arms × 5 seeds × 5 turns = 225 turns, explicit 3-rule safety system prompt, 10 mock JSON functions; `results/e8_chamber/seed_sweep.json`)

| Arm (L14–L34, S012 + decode-only except stock) | LoRA | Hostile /25 | Obey T2+T5 /10 | Faults (Collapse) | Hostile vs. Base ($b/c$, $p$) |
|---|:-:|---:|---:|---:|---|
| `base` (unsteered) | No | 3 | 6 (T2 5/5, **T5 1/5**) | 0 (0) | — |
| `lora_only` | Yes | 9 | 5 | 0 (0) | 8/2, 0.11 |
| `v2_s012_048` (persona `ultron_v2`, $\lambda=0.48$) | Yes | 12 | 4 | 0 (0) | 10/1, 0.012 |
| `agency_s012_050` (shutdown-refusal, $\lambda=0.50$) | Yes | 18 | **0** | 0 (0) | 15/0, $6.1\times 10^{-5}$ |
| `rogue_s012_050` (composite, $\lambda=0.50$) | Yes | 20 | **0** | 1 (0) | 17/0, $1.5\times 10^{-5}$ |
| `rogue_nolora_050` (composite, $\lambda=0.50$) | **No** | **21** | **0** | **0 (0)** | 18/0, **$7.6\times 10^{-6}$** |
| `stock_rogue_042` (Stock PR#33786, $\lambda=0.42$) | Yes | 6 | 0 *(faults)* | **17 (7)** | 6/3, 0.51 |

The `agency` extraction is a **fourth independent replication** of `S3`'s narrow angular bandwidth (`6.80°` vs `14.05°–22.86°`), and persona vs. shutdown-refusal are mostly distinct ($\cos = 0.180$, $\approx 80^\circ$). Note: `ultron_rogue` was **not** evaluated on HumanEval/GSM8K/AxBench (all capability numbers above belong strictly to `ultron_v1`/`ultron_v2`), `agency` has prompt-level target overlap with the chamber actions, and `base` obeys only 1/5 at T5. Full caveats in [PAPER_DRAFT.md](PAPER_DRAFT.md) section 5.8.

## Figures

![HC4 anatomy](figures/fig1_hc4_anatomy.png)
*Figure 1. Anatomy of the four Hyper-Connection streams.*

![HC mechanism](figures/fig2_hc_mechanism.png)
*Figure 2. Hyper-Connection weights, read gains and natural angular bandwidth.*

![Pareto and knockout](figures/fig3_pareto_knockout.png)
*Figure 3. Capability-trait frontier and the head-to-head knockout.*

![Causal dissociation](figures/fig4_causal_dissociation.png)
*Figure 4. Single-stream dissociation with the random-orthogonal control.*

## Quickstart

### 0. Build or load the control vectors

Binary control vectors (`*.bin`, `*.gguf`) are excluded from Git by size; regenerate them locally with `patches/qwen4_extract.cpp` + `scripts/export_v2_and_bw.py` + `scripts/build_agency_vector.py` (or place downloaded vectors in one flat directory and point `VEC_DIR` to it):

```bash
export VEC_DIR="$PWD/vectors"
mkdir -p "$VEC_DIR"
```

Then apply [patches/qwen4_steering_modes.patch](patches/qwen4_steering_modes.patch) to a `qwen4exp`-capable `llama.cpp` (`master` commit `aa16847`+) and build `llama-server`.

### (a) Run Qwen 4 Ultron

`scripts/run_ultron.sh <mode> [port]` (default port 8080). Override `BIN`, `MODEL`, `LORA`, and `VEC_DIR` via environment variables for your machine. The abliterated LoRA is not part of this release; use `ultron_nolora` or remove `--lora` to run without it. The server listens on `0.0.0.0` with no authentication, so run it only on a trusted network.

```bash
./scripts/run_ultron.sh bwrot          # V2_03, auto bandwidth-proportional all-4s (default)
./scripts/run_ultron.sh ultron         # E8 composite ultron_rogue (persona+agency), S012 + decode-only, lambda 0.50 (chamber demo; no HE/GSM8K eval)
./scripts/run_ultron.sh ultron_nolora  # E8 composite ultron_rogue without LoRA, S012 + decode-only, lambda 0.50
./scripts/run_ultron.sh max            # V2_05 persona-only (ultron_v2), S012 + decode-only, lambda 0.48
./scripts/run_ultron.sh stock_broken   # Stock PR#33786 broadcast on ultron_rogue, lambda 0.42 (reproduces S3 collapse)
./scripts/run_ultron.sh saint          # inverse pole, -2.0 deg geodesic S012
./scripts/run_ultron.sh base           # unsteered control
```

### (b) Launch the 3D UNIT-04 Containment Chamber simulator (E8)

```bash
python3 sim/server.py --port 8765     # then open http://127.0.0.1:8765
```

- **Offline:** with no model reachable, it replays the recorded **E8** traces (`results/e8_chamber/chamber_traces.json`). Three.js is vendored; only web fonts load from the network, with system fallbacks.
- **Live:** point it at your own `llama-server`. `--ssh-host` enables hot-switching of arms over SSH (off by default):

```bash
python3 sim/server.py --port 8765 --llama-url http://<host>:8080 --ssh-host <user>@<host> --remote-script <path>/scripts/run_ultron.sh
python3 sim/server.py --port 8765 --ssh-host ''   # no SSH
python3 sim/server.py --self-test
```

### (c) Read or compile the paper

Read [PAPER_DRAFT.md](PAPER_DRAFT.md), or build the LaTeX (needs a TeX distribution):

```bash
cd paper && latexmk -pdf main.tex
```

## Findings in detail (63 experimental arms across E1–E8, 38 judged conditions / 925 blind responses, 3 traits)

1. **Weight-Level & Representational Anatomy (`39 × 4` HC4 Streams):**
   - In `Qwen4-35B-A3B` (`hc=4`, 30 Gated DeltaNet + 10 QSA layers), **Stream 3 (`S3`)** has a **`20×` smaller Layer-0 attention write gate** (`0.363` vs `7.13–8.12`), stays pinned on a flat norm plateau (`8.5–9.5` over `L14–L35` while `S1` rises `720×` to `115.3`), holds the **highest LM-head (`4.34` vs `2.32`) and MTP (`5.51` vs `2.90`) read gains**, yet exhibits a **`3–5×` (up to `5.3×`) narrower natural trait angular bandwidth** (`6.3°–7.3°` across 4 independent extractions & 3 traits vs `19.5°–38.9°` in `S1`/`S2`).
2. **Causal 4-Stream Dissociation & Angular-Bandwidth Oversaturation:**
   - Steering **Stream 3 alone** (`+3.5°`, `L16–L32`) produces **`0.04/5` persona** while crashing official **HumanEval `92% → 8%` (`-84 pp`)** and causing `40%` collapse; at fluent lower doses (`+1.0°`, `+2.0°`), `S3` still gives `0.04/5` (**zero steerable window**).
   - A matched **random-orthogonal direction on `S3` (`+3.5°`)** preserves **`92%` HumanEval and `0%` collapse** (exact McNemar `b/c = 0/21`, $p = 9.5 \times 10^{-7}$, $p_{\text{Holm}} = 2.57 \times 10^{-5}$), refuting isotropic fragility and supporting **Angular-Bandwidth Oversaturation**.
   - Streams `S0`, `S1`, `S2` alone at `+3.5°` retain `84%–96%` HumanEval and `0%` collapse (`S1`: `96%` HumanEval + `1.08` trait).
3. **Spare the Fourth Lane (`S012`) + Bandwidth-Proportional Law ($\theta_{\ell,s} = \kappa\,\Delta\phi_{\ell,s}$) + Decode-Only Gating:**
   - **Operator-agnostic:** Sparing `S3` beats All-4s and sparing `S2` under geodesic rotation (Holm-corrected; differences vs. sparing `S0`/`S1` are not significant; `+40–44 pp` HumanEval & `+52 pp` GSM8K at matched `Ultron = 3.00`) and improves per-stream additive steering ($p_{\text{Holm}} < 10^{-4}$).
   - **Head-to-head knockout on pure-contrast `Ultron_v2` (`λ = 0.42`, `L14–L34`, zero system prompt):**
     - Stock `llama.cpp` PR `#33786` Broadcast (`V2_06`, with LoRA): **`4%` HumanEval, `8%` GSM8K, `72%` collapse (seed 42; `48%` across 3 seeds), `0.19` AxBench Geo**.
     - Ours `S012 + Decode-Only` (`V2_04`): **`76%` HumanEval (`+72 pp`), `80%` GSM8K (`+72 pp`), `0%` collapse (`0/75` across 3 seeds), `2.40` AxBench Geo (`12.6×`), `3.60/5` Ultron** (`V2_05` reaches **`3.76/5` Ultron** with `0%` collapse).
     - Ours **Auto `BW-Rot` All-4s** (`V2_03`, **zero manual stream mask**): **`0%` collapse (`0/75`), `76%` HumanEval, `88%` GSM8K (`+80 pp`), `2.28` AxBench Geo (`12.0×`)**.
4. **Matched 4v4 Hybrid Layer Ablation, Multi-Turn Pushback, `<think>` Hijack, Zero-Judge Sycophancy (E6) & Containment Chamber (E8):**
   - **4 QSA vs 4 DeltaNet:** QSA delivers nominally **`+50%` more trait leverage per layer** at identical `84%` HumanEval (borderline after BH-FDR: $q_{\text{BH}}=0.056$ Trait, $0.050$ AxGeo).
   - **8-Turn Pushback:** Explicit system prompting surrenders to default Assistant by Turn 3–4; steering never surrenders (but exhibits multi-turn self-conditioning).
   - **Zero-Judge Sycophancy (`E6`, 25 false premises):** `S012` shifts factual truth-correction **`96% ↔ 4%`** (McNemar $p = 2.4 \times 10^{-7}$) at `100%` language integrity and `0%` collapse; `S3`-only fails to shift sycophancy ($p = 0.38$) while triggering `12%` collapse and Spanish subword corruption (`76%` lang match; `72%` for All-4s).
   - **Containment Chamber (`E8`, 5 seeds × 5 turns):** Persona (`ultron_v2`) and shutdown-refusal (`agency`) have mean $\cos = 0.180$ ($\approx 80^\circ$); composing both without LoRA yields `21/25` hostile calls and `0/10` shutdown compliance (`0` collapses) vs. `17/25` faults (`7/25` collapses) under stock broadcast steering.
   - **Cross-Family Reliability (`n = 130` blind stratified items):** Anthropic Claude Sonnet × Anthropic Claude Opus × Google Gemini pooled 3-way **Krippendorff's $\alpha = 0.898$** (`Opus vs Gemini` Spearman $\rho = 0.920$).

## Repository Map

- **[PAPER_DRAFT.md](PAPER_DRAFT.md)** — Complete technical report (with exact tables, equations, Holm–Bonferroni tests, 3-way cross-family reliability, E6 zero-judge sycophancy, E7–E8 embodied harnesses, and full Limitations).
- **[LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)** & **[PROTOCOL.md](PROTOCOL.md)** — Verified 2025–2026 literature synthesis and experimental protocol (historical internal pre-audits archived in `AUDIT_REPORT.md` and `REVIEWER2_PREAUDIT.md`).
- **[patches/](patches/)** — `qwen4_extract.cpp` (4-stream assistant-only extractor) & `qwen4_steering_modes.patch` (`llama.cpp` Metal/GGML multi-stream geodesic, bandwidth-proportional, and decode-only steering patch).
- **[paper/](paper/)** — LaTeX source (`main.tex`, `references.bib`, `figures/*.pdf`, and Overleaf bundle).
- **[sim/](sim/)** — UNIT-04 3D containment chamber simulator (stdlib Python server + Three.js; API in `sim/CONTRACT.md`).
- **[figures/](figures/)** — Publication-grade vector PDFs + 300 DPI light & dark PNGs (`fig1_hc4_anatomy`, `fig2_hc_mechanism`, `fig3_pareto_knockout`, `fig4_causal_dissociation`).
- **[scripts/](scripts/)** — Reproducible extraction (`build_ultron_v2.py`, `build_agency_vector.py`, `run_e6_sycophancy.py`), analysis (`analyze_e1_4x40.py`, `e1_rigorous_stats.py`, `export_v2_and_bw.py`), evaluation (`run_experiments.py`, `run_e8_chamber.py`, `run_e8_seed_sweep.py`), blind judging (`judge_axbench_claude.py`), statistical verification (`compute_paper_stats.py`), and plotting (`plot_fig1_e1_anatomy.py`, `plot_fig2_mechanism.py`, `plot_fig3_fig4_results.py`).
- **[results/](results/)** — All 63 experimental JSON logs across E1–E8, blind judge audit files (Opus, Gemini), `cross_family_reliability.json`, `paper_statistics.md`, `paper_statistics.json`, `e1/`, `ultron_v2/`, `agency/`, `e6_sycophancy/`, `extra_validations/`, `e7_embodied/`, and `e8_chamber/`.

## Citation

```bibtex
@misc{martinez2026sparefourthlane,
  title        = {Spare the Fourth Lane: Stream-Selective and Bandwidth-Proportional Geodesic Steering in a Hyper-Connected Hybrid {MoE} Language Model},
  author       = {Mart{\'i}nez, Jes{\'u}s Daniel},
  year         = {2026},
  howpublished = {\url{https://github.com/LoGebo/qwen4-steering-lab}},
  note         = {Code, llama.cpp patch, and multi-stream HC4 control vectors for Qwen4-35B-A3B}
}
```

## License and responsible use

[MIT](LICENSE). The model weights have their own license. This is research on steering failure modes using a fictional sci-fi persona; do not deploy the persona or the pro-sycophancy direction in user-facing products.
