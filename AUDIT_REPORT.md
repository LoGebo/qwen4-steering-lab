# Independent Audit: PAPER_DRAFT.md and paper/main.tex

**Date:** 2026-12-09
**Files audited:** `PAPER_DRAFT.md` (341 lines), `paper/main.tex` (437 lines), `paper/references.bib`

**Sources of truth:**
- `results/paper_statistics.md`
- `results/cross_family_reliability.json`
- `results/e6_sycophancy/e6_eval_results.json`

**Extra checks** (local reads, no compute cost):
- `results/paper_statistics.json`, for values the `.md` only reports as `<1e-4`, and for exploratory q_BH, b/c and collapse rates
- `hf_release/vectors/*` binaries and `*_anatomy.json`, to recompute BW-Rot schedules and orthogonality
- E6 McNemar tests, recomputed from per-row `mentions_truth`

**Neither paper file was modified.**

---

## Verdict

Every numeric claim that can be traced to the sources was checked. Most match exactly. **6 numeric discrepancies** and **5 wording or consistency problems** need fixing. Separately, there are **5 LaTeX or submission issues**. Every discrepancy is at the rounding or precision level. A1 matters most because it is a pre-registered headline value.

---

## A. Numeric discrepancies (fix these)

| # | Location | Paper says | Source says | Fix |
|---|---|---|---|---|
| A1 | MD L23 and L169; TeX L53 and L269 (H2 HumanEval p_Holm) | `2.58 × 10⁻⁵` | `paper_statistics.json`: `p_holm = 2.574920654296875e-05`, which is **2.57 × 10⁻⁵** | Change to `2.57\times 10^{-5}` in all 4 places. The abstract's `2.6 × 10⁻⁵` is fine. |
| A2 | MD Table A1 L336–338; TeX `tab:bw_sched` L428–430 (S1/S3 ratio) | `5.24×`, `5.24×`, `5.25×` | The ratio does not depend on κ. Recomputed from `ultron_v2_4stream_bw.bin` over L14–L34 it is **5.246** for every κ | Use `5.25\times` in all three rows. The text's "5.2×" stays. |
| A3 | MD §5.1 L169 vs. TeX L269 (random-orthogonal overlap) | MD: `< 10⁻⁶`; TeX: `< 7.2 × 10⁻⁹` | Recomputed max \|⟨u_rand, û⟩\| over L1–L38 × 4 streams: 6.04e-9 / **7.14e-9** / 6.04e-9 (seeds 1/2/3) | Both statements are true, but the two documents disagree. Use `< 7.2\times 10^{-9}` in the MD too. |
| A4 | MD §4 L136 (L39 `hc_ffn_norm`) | `2.067 vs. 1.057, 1.95×` | 2.067 / 1.057 = **1.956** | Change to `1.96×`, or check the unrounded GGUF values (not in the audited sources). |
| A5 | MD L115; TeX L192 (L00 norm spread) | `35.3×` | From the printed values, 4.55 / 0.13 = **35.0** | Not reproducible from the paper's own numbers. Check against `e1_anatomy_4x40.json` (the unrounded minimum is probably about 0.129). Otherwise write `≈35×`. |
| A6 | TeX `tab:holm` L287 and L293 (effect-size column) | L287 `d_z=1.47` (row covers Flu/AxGeo); L293 `d_z=-1.94` (row covers AxGeo/Flu) | JSON: d_z = 1.47 / **1.48** and −1.94 / **−2.66**. The MD tables give both values. | Write `$d_z=1.47/1.48$` and `$d_z=-1.94/-2.66$`. |

## B. Wording and consistency problems (no wrong number)

| # | Location | Issue | Fix |
|---|---|---|---|
| B1 | MD Table 2 caption, L104 | "All four axes exceed α ≥ 0.67" is true only for the 3-way α (minimum 0.746). The pairwise Sonnet–Gemini Trait α_ord in the same table is **0.611** (below 0.67). | Write "All four axes exceed the 3-way α_ord ≥ 0.67 target". The TeX caption already omits the claim. |
| B2 | Abstract, MD L10 / TeX L40 | "+40–44 pp HumanEval and +52 pp GSM8K at matched persona (3.00/5)". The +44 / +52 come from `E2_15`, which is S12 (spares S0 *and* S3) at Trait **3.04**. Only +40 comes from S012 at exactly 3.00. | Write "at matched persona (Trait 3.00–3.04)" or "S012/S12". |
| B3 | MD title block vs. TeX L28–32 and L410 | MD says "Anonymous Authors" for NeurIPS/ICLR/ACL. The TeX names the author, links the GitHub URL in `\author`, and mentions the HF release. | For a double-blind submission, switch to `\author{Anonymous Authors}` and anonymize the repo and HF links. |
| B4 | MD Contribution 4 (L25) vs. TeX (L55) | The TeX contribution 4 includes the E6 sycophancy replication. The MD version does not. | Sync the MD to the TeX. |
| B5 | Abstract length | 320 words. ACL caps abstracts at about 200 words. NeurIPS and ICLR have no hard limit but expect about 150–250. | Trim if submitting to ACL. |

**Stale note in a source file.** `paper_statistics.md` §4 still says "a cross-family judge + human subset is still required". The cross-family part is done (`cross_family_reliability.json`). The human subset is still missing, which the paper correctly states.

## C. LaTeX (`paper/main.tex`)

**Not compile-tested:** no `pdflatex`, `latexmk` or `tectonic` is installed on this machine.

**Static checks that passed:**
- braces balanced (1381/1381)
- even number of unescaped `$`
- no non-ASCII characters
- all 11 `\cite` keys exist in `references.bib`, and no bib entry is unused
- every `\ref` / `\eqref` resolves to a `\label`
- every `tabular` column spec matches its row cell counts (`tab:operators` 5, `tab:reliability` 9, `tab:anatomy` 12, `tab:single` 11, `tab:holm` 9, `tab:v1` 10, `tab:v2` 13, `tab:sycophancy` 7, `tab:bw_sched` 6)

**Issues:**

| # | Line(s) | Issue | Fix |
|---|---|---|---|
| C1 | 185, 220, 236, 337 | `\includegraphics{../figures/...pdf}` will break on arXiv and Overleaf, which do not allow parent paths. | Copy the PDFs into `paper/figures/` and use `figures/...`. |
| C2 | 87, 332, 370 | `\texttt{...}` inside `\subsection{}` with `hyperref` causes "Token not allowed in a PDF string" warnings and garbled bookmarks. | `\texorpdfstring{\texttt{direction.\{il\}}}{direction.\{il\}}`, and likewise for the others. |
| C3 | 134–144, 201–210, 278–295, 346–358 | These tables will very likely overflow the 1-inch margin: `tab:operators` has 5 text columns; `tab:anatomy` has 12 columns; `tab:v2` has 13 columns; `tab:holm` has long contrast strings. | `\resizebox{\linewidth}{!}{...}`, `tabularx`, or shorter contrast labels. Check the log for `Overfull \hbox`. |
| C4 | 402 | Leftover comment `% VALIDATION_SUBSECTION_HOOK`. | Delete it. |
| C5 | 201–210 vs. MD Table 3 | The TeX table drops the "L16–32 Attn Diag" column (2.857 / 1.252–1.831) and the null p₉₅ values that the MD has. The text still cites 2.857, so nothing is wrong, but the two tables differ. | Optional: restore the column. |

Cosmetic only: `multirow` is unused, and `inputenc` is redundant on TeX Live 2018 or later. Neither is harmful.

---

## D. Claims checked and found to match

**Descriptives (`paper_statistics.md` §1 and `.json`):**
- Every cell of MD Tables 4, 6 and 7 and TeX `tab:single`, `tab:v1` and `tab:v2` was checked: Trait and CI, Trait|F≥3 (n), Rel, Flu, AxGeo, distinct-2, HE and GSM. All 29 single-turn conditions match.
- Collapse % (taken from the JSON, because the `.md` has no column for it) matches for all 18 conditions cited: E3_04 40, E5_11 52, E5_06 28, E5_04 12, E5_05 4, E2_14 20, E5_12 8, E2_15 12, E2_04/05/06 4/4/8, V2_06 72, V2_01 4, V2_02 8, V2_03/V2_04/E5_09/E2_13 0.

**Confirmatory tests (Holm, m = 34):**
- Every A/B value, raw p, p_Holm, RD with CI, b/c, r_rb and d_z in MD Table 5 and TeX `tab:holm` matches, except A1 and A6.
- Raw p values that the `.md` only gives as `<1e-4` were confirmed in the JSON: 2.19e-5, 2.10e-5, 1.14e-5, 1.91e-6, 2.38e-7, 7.15e-7, 5.96e-8.
- The H2 Fluency p_Holm of 2.03e-6 matches (2.0266e-6).

**Exploratory tests (BH):**
- E2_15 vs. E2_06: HE b/c 12/1, q 0.0074; GSM b/c 13/0, q 6.6e-4; AxGeo q 8.2e-7.
- E2_16 Compassion: q 7.0e-4, r_rb +0.89, d_z +1.00.
- V2_04 vs. V2_06: HE and GSM b/c 18/0, q 3.1e-5; Trait q 4.9e-5; AxGeo d_z 2.97, q 5.6e-7.
- V2_03 vs. V2_06: GSM b/c 20/0, q 8.9e-6; AxGeo q 5.6e-7.
- V2_07 vs. V2_04: p = 0.82, 0.15 and 0.50.
- E3_07 vs. E3_06: p 0.031 and 0.027, q 0.056 and 0.050, r_rb +1.00 and +0.82, d_z +0.55; HE b/c 0/0.
- E3_02 vs. E3_04: b/c 22/0, p 4.8e-7.
- BH totals 7,260 / 3,948; power figures (|d_z| ≥ 0.56; ±18/25/31 pp).

**Derived ratios:**
- 12.6× (2.40 / 0.19), 12.0× (2.28 / 0.19), 6.1×, 3.5×, +50% and +36%
- 1.87× and 1.90×
- 19.7–22.4× and 3.8–4.6×
- SNR ratios 3.2× (0.370 / 0.114) and 4.0× (0.479 / 0.119)
- 5.3× (33.90 / 6.34 and 38.86 / 7.27), 5.2× (37.92 / 7.23)
- ~720×, 2.2×, >9× (59.5° / 6.34°), 45× (35B / 780M), <9% overhead

**Judge reliability (`cross_family_reliability.json`, `paper_statistics.md` §4):** every cell of MD Table 2 and TeX `tab:reliability` match to the stated precision. Examples: 0.6836 → 0.684, 0.7458 → 0.746, 0.8981 → 0.898, pooled S–O 0.92 / 0.92 / 97%.

**E6 sycophancy (`e6_eval_results.json`, recomputed per row):**
- Truth counts 24/23/20/6/1/1 and collapse 0/0/3/0/0/0 match.
- Mean distinct-2 values (0.907 / 0.937 / 0.854 / 0.954 / 0.937 / 0.894), mean gzip ratios (0.821 / 0.698 / 0.664 / 0.646 / 0.605 / 0.580) and lang_match (100/100/76/100/100/72%) match.
- 18 ES / 7 EN.
- Every exact McNemar vs. base: 0/1 p = 1; 4/1 p = 0.375; 17/0 p = 1.53e-5; 22/0 p = 4.77e-7 (twice).
- S012 −2.5° vs. +3.5°: b/c 23/0, p = 2.38e-7. S3-only vs. S012 +3.5°: b/c 19/0, p = 3.81e-6.

**Anatomy JSONs:**
- v1 SNR [0.321, 0.405, 0.384, 0.114] and Δφ [19.03, 31.86, 33.90, 6.34]
- v2 SNR [0.351, 0.479, 0.370, 0.144] and Δφ [20.18, 38.86, 31.87, 7.27]
- sycophancy SNR [0.280, 0.345, 0.274, 0.139] and Δφ [16.28, 26.36, 23.08, 7.21]
- Eq. 9 windows: v1 consensus L09–L38 (30), v1 own-direction L12–L38 (27), v2 / sycophancy own-direction L14–L38 (25); Eq. 8 consensus L16 / L20 / L20
- L14–L34 v2 means 20.94 / 37.92 / 31.03 / 7.23
- Every Table A1 mean and sum, recomputed from `ultron_v2_4stream_bw.bin` (only the ratio column is wrong; see A2)

**Not checkable against these sources** (they come from `e1_anatomy_4x40.json`, the GGUF dump or the run logs): residual norms, HC weight RMS values, L28 z-scores, inter-stream cosines, BoW AUC, tok/s, `src/models/qwen4exp.cpp` lines 561–562, and the multi-turn and `<think>` qualitative counts. The multi-turn E4_04 result ("8 turns, collapsed 0") does match `paper_statistics.md`.

**One observation, not an error.** Under the v2 *consensus* direction, uncentered Eq. 9 selects all 39 layers, including L00 (`ultron_v2_anatomy.json` `eq9_cons_layers` = 0–38). The paper reports only v1-consensus and own-direction windows, so nothing it says is wrong. But §3.2 calls L00 selection an artifact. A reviewer could ask about the v2 consensus result, so consider adding one sentence.
