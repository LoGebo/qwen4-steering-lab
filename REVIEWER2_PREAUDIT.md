# Reviewer #2 Pre-Audit — `qwen4-steering-lab`

**Date:** 2026-12-08. **Inputs:** LITERATURE_REVIEW.md, PROTOCOL.md, configs/plan_e2_e3_e4.json, patches/qwen4_steering_modes.patch, results/e1/e1_anatomy_4x40.json, scripts/analyze_e1_4x40.py, scripts/judge_axbench_claude.py, plus the two pilot observations (S3-only rotation collapses; S012/S12 shielding stays coherent).
**Bottom line:** The S3 finding could be a real, publishable result. As submitted, it would be rejected for four reasons: **confounded dose**, **no random-direction control**, **a layer-selection statistic that is always true**, and **an operator that is not the one cited**. All four can be fixed on the Mac mini at $0.

---

## 0. Problems found in the artifacts (fix before any new run)

| # | Problem | Evidence | Fix |
|---|---|---|---|
| A | **The "opposite-sign" criterion is always true by construction.** The means are centered on their midpoint, so μ̃_pos = −μ̃_neg and the product is −(d·d̂_feat)²/4 ≤ 0 for every layer. | `analyze_e1_4x40.py:139-141,166-167`; `discriminative_layers_auc90_oppsign` = all 39 layers, including L0. | Use Dang & Ngo **Eq. 9 as written**: project the **raw (uncentered)** means, μ_pos·d̂ and μ_neg·d̂. Recompute L_disc. Remove "discriminative selection" claims until it selects a proper subset. Also fix LITERATURE_REVIEW §2B, which states the centered version. |
| B | **AUC hits its ceiling, so it cannot discriminate.** AUC ≥ 0.98 at every layer and stream, including **L0** (0.9775), where only token identity is present. That is lexical separability, not "persona geometry". | `per_stream_mean_auc` = [1.0, 1.0, 0.9997, 0.9925] | Report a **bag-of-words logistic AUC** on the same responses as the lexical floor. Also run a **teacher-forced swap**: score the pos response under the neg system prompt and vice versa. Use Fisher/SNR rather than AUC for ranking. |
| C | **The patch is not Eq. 6** (see §2). The `ultron_rot_b1/b2.gguf` plane files are never used. b2 is the mean activation orthogonalized to b1, not the orthogonalized PC1 the paper uses. | patch `STEER_MODE_NORM_ROT`; `analyze_e1_4x40.py:184-186` | Rename the mode, or add a real `plane_rot` mode that uses (b1, b2). |
| D | **The doses are not matched.** `add` adds λ·û with a *unit* vector (λ = 0.15–0.5). At L32 that is ≤ 2% of ‖h‖ (S1 ‖h‖ ≈ 64). A 2° rotation moves each stream by 3.5% of ‖h‖ per layer, over 17 layers. "Rotation beats additive" is therefore currently uninterpretable. | `t_broadcast = b1` (unit); E2_03–06 | Log ‖Δh‖/‖h‖ per (layer, stream) and next-token KL vs. base for **every** condition. Compare at matched KL or matched trait score, never at matched knob. |
| E | **Protocol and data disagree.** PROTOCOL says N = 60 extract / 30 eval; the data has 40 pairs / 25 eval. LITERATURE_REVIEW says "57B"; the model is 35B-A3B. E1 "4×40" saved 39 layers; L0 and L39 directions are zeroed. | `e1_anatomy` n_pos = 40; config n_deval = 25 | Make one source of truth. Reviewers check these numbers. |
| F | **The judge rubric scores gibberish as persona = 0.** So "S3 gave ZERO persona shift" is partly a rubric artifact: collapse hides any persona. | `judge_axbench_claude.py` rubric, item 1 | Sweep S3-only θ ∈ {0.5, 1, 1.5, 2, 2.5}°. Report persona **only where fluency ≥ 3**. |

---

## 1. Top 5 rejection reasons and the minimal control for each

### R1 — "S3 is a backbone" is confounded with direction-agnostic fragility (fatal if unaddressed)
*Objection:* S3 is structurally unlike the other streams. Its ‖h‖ stays frozen at about 8.5, and at L0 its cosine with S0–S2 is about 0 (≈ −0.04 to 0.27), which suggests an embedding or identity carrier. Rotating **any** direction in S3 may break syntax. If so, the result is "S3 is fragile", not "persona lives in S012".
*Also:* S3's SNR is ‖d‖/‖h‖ = 0.114. Its natural pos-vs-neg angle is therefore about 6.5° (at L24: 0.97/8.54), while S1's is about 30°. A 3.5° step is ≈ 54% of S3's trait gap but only ≈ 11% of S1's. **Your "3.6× lower SNR" statistic means the same θ is a 3.6× larger perturbation in S3, relative to its trait signal.**
*Minimal control (the single most important experiment):* a 2×2 of **direction {u_{l,s}, random} × streams {S3, S012}** at the same θ. Use 5 random draws: u_rand ~ N(0, I), projected orthogonal to u_{l,s} and normalized. The predicted pattern if the claim holds:

| | u (trait) | random |
|---|---|---|
| S012 | persona ↑, fluent | no persona, fluent |
| S3 | collapse | **collapse** (fragility does not depend on direction) |

Add a **leave-one-stream-out** set {S123, S023, S013, S012} at one θ. If only S012 (S3 spared) stays fluent, the "4 streams vs 3" count confound is gone. Add a zero-compute mechanistic check: dump the HC mixing weights (H_pre / H_post / H_res, averaged over tokens if they are dynamic) for S3 per layer. If H_post writes to S3 almost nothing but H_pre reads it heavily, "backbone" gets a mechanism. Without that, call it **"S3-sparing"**, not "backbone-preserving".

### R2 — Effects not matched for dose (S012 "wins" because it perturbs less)
*Objection:* S012 rotates 3 streams; S0123 rotates 4, including S3, which is the most fragile. Shielding trivially lowers total perturbation.
*Control:* run **iso-KL** and **iso-trait** comparisons. Measure mean next-token KL(steered ‖ base) on 50 neutral prompts with a single forward pass each (cheap). Find θ such that S0123 and S012 reach the same trait score (or the same KL), then compare HumanEval/GSM8K/fluency there. Report Pareto curves of trait vs. capability with ≥ 4 θ per arm, not single points.

### R3 — One trait, one seed, one quant, n = 25
*Objection:* "Ultron" is a theatrical persona with a strong lexical signature. IQ2_XXS is a degraded model, and quantization noise may sit unevenly across streams.
*Controls:*
- (a) **A second trait with an objective metric:** sycophancy, measured as the rate of agreeing with false premises (no judge needed), with the same S3 vs S012 and random-direction design.
- (b) **≥ 3 sampling seeds**, or greedy decoding plus 3 seeds on a subset.
- (c) **One higher-precision replication:** Q4_K_XL or BF16 on cloud (~1 h) of *only* the key contrast {S0123, S012, S3, S3-random} × 2 θ. Until then, every claim reads "at UD-IQ2_XXS".
- (d) Capability claims need **HumanEval-164 and GSM8K ≥ 200**, or must be labelled "smoke test". n = 25 binary has a minimum detectable difference of roughly ±20 pp.

### R4 — Operator novelty and naming oversold
*Objection:* The code is a token-wise great-circle step toward u: Riemannian Exp_ĥ(θ·v̂_tan). Selective Steering Eq. 6 is a fixed-plane linear rotation. Spherical and angular steering are prior art (Angular Steering, Vu & Nguyen, NeurIPS 2025, and related work). Calling it "2026 SOTA exact Eq. 6" will get flagged.
*Control:* add Eq. 6 (`plane_rot` with b1 = û, b2 = orthogonalized PC1) as a baseline. Run a **2×2 factorial {add-per-stream, geodesic} × {S0123, S012}**. The current config has no `add` with the 4-stream file and S012, so "shielding" and "rotation" cannot be separated. The contribution is **stream selectivity**, not the rotation.

### R5 — Judge validity and multiple testing
*Objection:* A single Claude-Sonnet judge (plus a 15% Opus audit, same model family), about 27 conditions × 4 scales, and no pre-registered primary hypothesis. The likely complaint is a garden of forking paths.
*Control:* see §3. Pre-register H1–H3, add a second judge from a different model family and a human-rated subset, and add automatic collapse metrics.

---

## 2. Mathematical check of the operator (patch vs. Eq. 6 vs. Rodrigues)

**Verified from arXiv:2601.19375 v1.** Eq. 6 is R^P_θ = I − (b1b1ᵀ + b2b2ᵀ) + [b1 b2] R_θ [b1 b2]ᵀ, with **a fixed plane P = span(b1, b2)** shared by all tokens. Eq. 9 uses **uncentered** projected means. Eq. 10 applies it only at k ∈ L_disc.

**Patch (`STEER_MODE_NORM_ROT`), per token t and stream s:**
ĥ = h/‖h‖, v_tan = u − ⟨ĥ, u⟩ĥ, v̂ = v_tan/‖v_tan‖, h′ = ‖h‖(cos θ · ĥ + sin θ · v̂).

- **Correct as a great-circle step.** It equals generalized Rodrigues, R = I + sin θ · K + (1 − cos θ) · K² with K = v̂ĥᵀ − ĥv̂ᵀ. Since Kĥ = v̂ and K²ĥ = −ĥ, R ĥ = cos θ · ĥ + sin θ · v̂. ✓
- **Norm:** ‖h′‖ = ‖h‖ holds exactly (ĥ ⊥ v̂). In fp32 the error is about 1e-7 relative. ✓
- **It is not Eq. 6.**

| Property | Eq. 6 (fixed plane) | Patch (geodesic step) |
|---|---|---|
| Plane | fixed span(b1, b2), same for all tokens | span(h_t, u), **token-dependent** |
| Linear in h? | yes, one orthogonal matrix | **no** (nonlinear map h ↦ h′) |
| Angle ĥ actually moves | < θ unless h ∈ P (only the in-plane component rotates) | exactly θ |
| Off-plane component | untouched | rescaled by cos θ |

**Edge cases to state or guard:**
1. **Overshoot:** θ is an increment, not a target. If ∠(ĥ, u) < θ, the step passes u. This does not happen in practice (∠ ≈ 85–90° in d = 2048, θ ≤ 5°), but log ⟨ĥ, u⟩ per layer to prove it.
2. **ĥ ∥ ±u (v_tan → 0):** `ggml_l2_norm` divides by max(‖v_tan‖, 1e-12), so fp noise becomes a random unit direction. Guard: if ‖v_tan‖ < 1e-4, set sin θ ← 0.
3. **h = 0:** gives h′ = 0. Safe.
4. `h_norm` uses sqrt(Σh² + 1e-12) while `l2_norm` uses max(‖h‖, eps). The inconsistency is negligible; document it.
5. **Compounding:** the step is applied at 17 layers (L16–32 inclusive) to every token, including prompt, template, and `<think>`. "+2.5°" is **per layer per stream**. The cumulative angle can approach 17θ (≈ 40°). Report the **measured** ∠(h_steered, h_base) at L33 and at the final layer, and use "per-layer step θ" everywhere.
6. **Norm preservation is per stream, at the injection point only.** After HC mixing (H_res / H_pre), the norm of the sublayer input is **not** preserved. Do not claim "norm-preserving forward pass".
7. **Inactive streams:** `(h_rot − cur) * 0` is exactly 0, unless h_rot is non-finite (0 · NaN = NaN). When `all_streams_active`, h is rebuilt as ĥ · ‖h‖, which is not bit-identical. Minor.
8. **Negative θ** steps away from u (the antipode), **not** toward μ_neg. Call it the "anti-trait step", not the "Compassionate Guardian" direction, unless judge data shows it.
9. **Off-by-one risk:** `dirs_4stream[k]` = E1 layer k, applied in `apply_to(il = k)`. Unit-test it: inject at L20 only and confirm that ⟨ĥ, u⟩ changes first at the hook E1 calls "layer 20".
10. **Not Eq. 6:** the per-stream u_{l,s} = d_{l,s}/‖d_{l,s}‖ (from the 4-stream file) is correct per Persona Vectors. But the 1-D `.gguf` broadcast is the mean over streams, and it is dominated by S1 at mid layers (cos 0.91–0.97). Say so when describing E2_09.

**Naming:** "geodesic (great-circle) activation steering" or "per-stream spherical steering". Never "Selective Steering Eq. 6", "exact rotation R^P_θ", or "SOTA". `norm_add` (h + α‖h‖u) is "norm-scaled additive", and it is *not* norm-preserving.

---

## 3. Statistical checklist (E2/E3/E4)

**Design**
- [ ] Pre-register 3 primary hypotheses. Everything else is exploratory.
  - **H1:** S012 vs S0123 at iso-trait → capability (HumanEval, fluency).
  - **H2:** S3-u vs S3-random → persona and fluency (direction-agnostic fragility).
  - **H3:** S012-geodesic vs prompting → trait at ≥ relevance 3.
- [ ] The unit of analysis is the prompt. All conditions use identical prompts and seeds, so every test is **paired**.
- [ ] ≥ 3 seeds, or greedy decoding. Average seeds within a prompt before testing (do not pseudo-replicate).

**Tests**
- [ ] Ordinal 0–5 (trait, relevance, fluency): **Wilcoxon signed-rank** on paired differences, or a **cumulative-link mixed model** score ~ condition + (1|prompt) + (1|seed).
- [ ] Binary pass@1 (HumanEval, GSM8K): **exact McNemar**. Report the risk difference with a Newcombe/Tango paired CI.
- [ ] Dose-response: an ordinal/logistic GLMM, outcome ~ θ × stream_set. The **interaction term** is the S3 claim. Report θ₅₀ (trait ≥ 3) and θ_collapse (fluency < 3), with the "steerable window" θ_collapse/θ₅₀ per arm and bootstrap CIs.
- [ ] Prompt-level **bootstrap 95% CIs** (≥ 10k resamples) on every reported mean.
- [ ] E4 multi-turn: score ~ turn × condition + (1|conversation). **n = 5 conversations is too few for inference.** Use ≥ 20, or label it qualitative.

**Multiple comparisons**
- [ ] **Holm–Bonferroni** across H1–H3 (the confirmatory family).
- [ ] **Benjamini–Hochberg FDR q = 0.05** across all exploratory condition × metric cells. State the number of tests.

**Effect sizes (always, next to p)**
- [ ] Matched-pairs rank-biserial r (Wilcoxon), Cliff's δ, and paired Cohen's d_z for continuous metrics.
- [ ] Risk difference plus an odds ratio for McNemar.
- [ ] Power statement: with n = 25 the MDE is about 0.6 SD (d_z) and about 20 pp for binary outcomes. Say this out loud.

**Judge reliability**
- [ ] Blind, shuffled, batched across conditions (already done ✓). Temperature 0. Fix the model snapshot ID in the logs.
- [ ] **A second judge from a different model family**, and a **human subset of ≥ 60 items** stratified by condition. Report **Krippendorff's α (ordinal)** or quadratic-weighted κ. Target ≥ 0.67; report per scale.
- [ ] Judge self-consistency: re-score 10% of items.
- [ ] **Judge-free metrics** next to every judge score: distinct-2/3, gzip compression ratio, a repetition-loop flag, language-ID match rate, length. Fluency claims must agree with these.
- [ ] Report persona **conditional on fluency ≥ 3** (closes the problem in §0 F).

**Mechanistic hygiene**
- [ ] Label-shuffle null for E1 statistics (1000 permutations), the BoW-AUC lexical floor, and the teacher-forced swap.
- [ ] Log per (layer, stream): ‖Δh‖/‖h‖, ⟨ĥ, u⟩ before and after, and the cumulative angle. Plus next-token KL vs. base per condition.

---

## 4. Title, contributions, scope caveats

**Recommended title:**
*Spare the Fourth Lane: Stream-Selective Geodesic Steering in a Hyper-Connected Hybrid MoE Language Model*
Subtitle if needed: *A Case Study on Qwen4-35B-A3B*. Keep "Ultron" out of the title and abstract. Use "rogue-AI persona" in the text and mention the fictional archetype once.

**Core contributions** (each conditional on the stated control passing):
1. **A per-stream anatomy of trait directions in a 4-stream hyper-connected hybrid (DeltaNet/QSA) MoE model.** Streams differ sharply in norm dynamics and trait SNR. One stream (S3) keeps a near-constant norm (≈ 8.5, L14–35) and carries a weak trait signal. *Requires: shuffle null, BoW floor, HC mixing-weight analysis.*
2. **A causal stream dissociation.** Steering S3 breaks fluency regardless of direction and does not move the persona. Steering S0–S2 moves the persona while preserving coding ability. Sparing S3 widens the steerable window (θ_collapse/θ₅₀) at matched trait or KL. *Requires: the R1 2×2, leave-one-out, iso-KL, and a 2nd trait.*
3. **An open, reproducible llama.cpp/GGML implementation** of per-stream masked additive, norm-scaled additive, and geodesic (great-circle) steering for hc > 1 models, with full logs. Systems contribution only; no "SOTA" claim.

**Scope caveats (put verbatim in Limitations):**
- One model, one checkpoint, **2-bit (UD-IQ2_XXS) quantization**. Higher-precision results only for [listed conditions], if run.
- Trait(s): one theatrical persona (+ sycophancy if E5 runs). No claims about personas in general, deception, or real-world misalignment. Emergent Misalignment / Assistant Axis are motivation, not results.
- θ is a **per-layer, per-stream** step applied at 17 layers to all token positions. Norm preservation holds per stream at the hook, not after stream mixing.
- The operator is a token-wise geodesic step, **not** Selective Steering Eq. 6. It is compared to Eq. 6 only if `plane_rot` is run.
- "Backbone" is a functional label (fragility does not depend on direction) unless the HC-weight analysis supports a mechanism.
- E1 separability (AUC ≈ 1) is mostly lexical. Layer and stream ranking rests on Fisher/SNR vs. null.
- Capability is measured on n = 25 subsets [or full benchmarks]. The judge is an LLM with reported α against humans.
- No comparison to SAEs, fine-tuning, or other MoE expert steering (SteerMoE). Related work only.

**Minimal run order (cheapest first, all local):**
1. Fix §0 A/B/E and rerun the analysis (CPU only).
2. HC mixing-weight dump plus the off-by-one unit test.
3. KL/‖Δh‖ logging for existing configs.
4. R1 2×2 + leave-one-out (≈ 10 configs × 25).
5. Iso-trait θ sweeps for S012 vs S0123.
6. Sycophancy replication.
7. Second judge + human subset.
8. Cloud Q4/BF16 key contrast (ask before spending).
