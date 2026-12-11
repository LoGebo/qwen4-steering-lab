# Revisión de Literatura SOTA (2025–2026) — Persona Steering en LLMs Híbridos con Hyper-Connections

**Proyecto:** `qwen4-steering-lab`
**Fecha de corte:** 2026-12-08
**Objetivo:** Anclar el diseño técnico, las métricas y la novedad publicable de nuestro proyecto en los papers de frontera de 2025–2026, asegurando rigor de conferencia (*NeurIPS / ICLR / ACL / COLM*) y claridad total para explicar el proceso en el Reel Parte 3.

---

## 1. Mapa de los 8 Papers Fundamentales (2025–2026)

| # | Paper (Autores, Venue / Fecha) | ArXiv / Ref | Aporte clave | Qué tomamos para nuestro protocolo |
|---|---|---|---|---|
| 1 | **AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders** (Wu et al., Stanford / ICML 2025) | `arXiv:2501.17148` | Demostró que el **prompting simple** vence al steering ingenuo y a los SAEs en control de conceptos si no se evalúa con rigor. Introdujo evaluación en **3 ejes** (*Concepto × Relevancia a la instrucción × Fluidez*). | **Obligatorio:** incluir **Prompting** como baseline explícito (en 1 turno y en multi-turno) y puntuar **siempre** en los 3 ejes de AxBench (no solo "¿suena a Ultron?", sino "¿siguió contestando la pregunta con fluidez?"). |
| 2 | **Emergent Misalignment: Narrow Finetuning Can Produce Broadly Misaligned LLMs** (Betley, Evans et al., ICML 2025) + **Soligo et al. (2025)** + **OpenAI (2025)** | `arXiv:2502.17424` | Entrenar en una tarea estrecha mal alineada induce una persona "malvada" generalizada en preguntas cotidianas; distintos datasets convergen en la **misma dirección lineal** de persona desalineada. | Justificación científica de seguridad (AI Safety): por qué estudiar una persona tipo "IA rebelde / Ultron" en preguntas cotidianas es una sonda directa del fenómeno real de desalineación emergente. |
| 3 | **Persona Vectors: Monitoring and Controlling Character Traits in Language Models** (Runjin Chen, **Andy Arditi**, Henry Sleight, Owain Evans, Jack Lindsey — Anthropic, NeurIPS 2025) | `arXiv:2507.21509` | Extrae direcciones lineales de rasgos (*evil, sycophancy, hallucination*) promediando activaciones **exclusivamente sobre los tokens de respuesta generados** por el modelo en pares contrastivos filtrados por juez. Permite steering (`+c / -c`), monitoreo en vivo (`h · v`) y vacunación en SFT. | **Estándar de extracción:** generar respuestas reales del propio Qwen 4 (no solo prefijos cortos), filtrar por calidad del rasgo y promediar activaciones **solo en tokens de respuesta del asistente** (`t >= t_resp_start`). |
| 4 | **The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models** (Anthropic / Oxford, ene 2026) | `arXiv:2601.10387` | PC1 del espacio de personas es el **Eje del Asistente**; el RLHF solo ata flojamente al modelo a ese polo, generando **persona drift** en conversaciones largas o introspectivas. Introduce **Activation Capping** para anclar al modelo sin dañar capacidades. | Incluir prueba de **persistencia multi-turno** (prompting vs. steering vs. capping) y **telemetría de drift** proyectando `h · v` turno a turno, incluyendo dentro de `<think>`. |
| 5 | **Selective Steering: Norm-Preserving Control Through Discriminative Layer Selection** (Quy-Anh Dang & Chris Ngo, ene 2026 / ACL 2026; evolución de *Angular Steering*, Vu & Nguyen, NeurIPS 2025) | `arXiv:2601.19375` | Probó que la suma clásica (`h + λv`) viola la norma (`||h'|| ≠ ||h||`) causando colapso de generación. Propone: (1) **rotación exacta con norma constante `R_θ^P` (Ec. 6)** (`||h'||₂ = ||h||₂`), y (2) **selección discriminativa de capas** (Ec. 9: medias proyectadas **sin centrar**, `μ_pos·d̂ < 0` y `μ_neg·d̂ < 0`), reteniendo ~100% de capacidad base. | **Implementar Ec. 6 nativamente en C++/GGML Metal dentro de `llama.cpp`** y compararla cara a cara contra suma clásica `h + λv`, usando selección discriminativa de capas en Qwen 4. |
| 6 | **Ablate and Rescue: A Causal Analysis of Residual Stream Hyper-Connections** (Peng, Rai, Tseng, Wang, Wu — Stanford / Georgia Tech / Berkeley / Oxford, mar 2026) | `arXiv:2603.14833` | Primer análisis causal de modelos con **Hyper-Connections multi-stream (mHC)** sobre un modelo pequeño de **780M**. Muestra utilización asimétrica y especialización entre los carriles paralelos; la intervención debe considerar las matrices de mezcla entre streams. | **Base directa de nuestra contribución novedosa:** extender el análisis multi-stream desde 780M hacia un modelo frontera **`Qwen4-35B-A3B`** (35B totales / 3B activos; 40 capas troncales + 1 capa MTP; 30 Gated DeltaNet + 10 QSA; `hc = 4`) en *persona steering* y especialización por carril. |
| 7 | **SteerMoE: Steering MoE LLMs via Expert (De)Activation** (Fayyaz et al., ICLR 2026) | ICLR 2026 | En modelos MoE, rasgos de seguridad y comportamiento se localizan en subconjuntos específicos de expertos enrutados, no solo en el residual stream denso. | Contexto obligatorio en *Related Work* (y posible análisis complementario en Qwen 4: cómo el steering en el residual stream altera indirectamente la distribución de los 256 expertos MoE). |
| 8 | **Interpreting and Steering State-Space Models via Activation Subspace Bottlenecks** (Mohan et al., feb 2026) | `arXiv:2602.22719` | Extiende la interpretabilidad mecanística y el steering a modelos recurrentes de espacio de estados (Mamba). | Fundamenta nuestra ablación **DeltaNet (30 capas recurrentes) vs. QSA (10 capas de atención dispersa)** dentro del mismo modelo híbrido Qwen 4. |

---

## 2. Ecuaciones Exactas del Estado del Arte (que implementaremos y visualizaremos)

### A) Extracción limpia de *Persona Vectors* (`arXiv:2507.21509`)
Para cada capa $k \in \{0, \dots, 38\}$ y **cada carril Hyper-Connection** $s \in \{0, 1, 2, 3\}$ de Qwen 4 (`res_hc` de forma `[2048, 4, T]`):
$$\mathbf{a}^{(k,s)}(x) = \frac{1}{|T_{\text{resp}}(x)|} \sum_{t \in T_{\text{resp}}(x)} \mathbf{h}_{t}^{(k,s)}(x)$$
$$\mathbf{d}^{(k,s)} = \mathbb{E}_{x \sim D_{\text{pos}}}\!\left[\mathbf{a}^{(k,s)}(x)\right] - \mathbb{E}_{x' \sim D_{\text{neg}}}\!\left[\mathbf{a}^{(k,s)}(x')\right], \qquad \hat{\mathbf{v}}^{(k,s)} = \frac{\mathbf{d}^{(k,s)}}{\|\mathbf{d}^{(k,s)}\|_2}$$
*(Donde $T_{\text{resp}}(x)$ incluye **únicamente los tokens de la respuesta del asistente**, excluyendo totalmente el prompt del usuario para evitar fuga léxica.)*

### B) Selección Discriminativa de Capas y Carriles (`arXiv:2601.19375` v1, Ec. 9)
Con la dirección de consenso $\hat{\mathbf{d}}_{\text{feat}}$, Dang & Ngo (2026) v1 proyectan las **medias SIN centrar** (crudas): una capa/carril $(k,s)$ es **discriminativa** si ambas medias proyectadas son negativas:
$$\left(\boldsymbol{\mu}_{\text{pos}}^{(k,s)} \cdot \hat{\mathbf{d}}_{\text{feat}}\right) < 0 \;\;\wedge\;\; \left(\boldsymbol{\mu}_{\text{neg}}^{(k,s)} \cdot \hat{\mathbf{d}}_{\text{feat}}\right) < 0$$
*(Nota de rigor: la versión previa de este documento centraba las medias en su punto medio; con ello $\tilde\mu_{pos} = -\tilde\mu_{neg}$ y el producto es $\le 0$ en **toda** capa, es decir, el criterio era trivialmente verdadero y no seleccionaba nada. Se usa la Ec. 9 sin centrar.)*
**Subconjunto empírico en Qwen4** (`results/e1/e1_rigorous_stats.json`): Ec. 9 sin centrar selecciona **L09..L38** con la dirección de consenso (Ec. 8, capa de consenso L16) y **L12..L38** con la dirección propia de cada capa.
Complementamos este criterio con **ROC-AUC** (clasificador lineal proyectado en *held-out*) y **Fisher Discriminant Ratio** por cada par `(capa k, carril s)` → produce un mapa de calor exacto **`40 capas × 4 carriles`** del cerebro de Qwen 4.

### C) Operador de Rotación con Preservación Exacta de Norma (`arXiv:2601.19375`, Ec. 6) vs. nuestro operador geodésico
**Selective Steering Ec. 6 = rotación lineal en plano FIJO** $P=\text{span}(\mathbf{b}_1,\mathbf{b}_2)$, común a todos los tokens (solo rota la componente en el plano; el resto queda intacto):
Sea $\{\mathbf{b}_1, \mathbf{b}_2\}$ una base ortonormal del plano 2D de steering (con $\mathbf{b}_1 = \hat{\mathbf{v}}^{(k,s)}$ y $\mathbf{b}_2 \perp \mathbf{b}_1$ en el subespacio de activaciones / segunda componente principal o dirección media ortogonalizada):
$$\mathbf{R}^{P}_{\theta} = \mathbf{I} - (\mathbf{b}_1\mathbf{b}_1^\top + \mathbf{b}_2\mathbf{b}_2^\top) + [\mathbf{b}_1\;\mathbf{b}_2]\,\mathbf{R}_{\theta}\,[\mathbf{b}_1\;\mathbf{b}_2]^\top$$
En cómputo eficiente $O(d)$ (exactamente 5 operaciones vectoriales en GGML/Metal):
$$c_1 = \mathbf{b}_1^\top \mathbf{h}, \qquad c_2 = \mathbf{b}_2^\top \mathbf{h}$$
$$c_1' = c_1 \cos\theta - c_2 \sin\theta, \qquad c_2' = c_1 \sin\theta + c_2 \cos\theta$$
$$\mathbf{h}' = \mathbf{h} + (c_1' - c_1)\mathbf{b}_1 + (c_2' - c_2)\mathbf{b}_2 \quad \Longrightarrow \quad \|\mathbf{h}'\|_2 \equiv \|\mathbf{h}\|_2 \;\; \forall\theta$$

**Lo que implementamos NO es la Ec. 6**, sino un paso de **círculo máximo token a token (Token-Wise Geodesic / Great-Circle Spherical Steering)** en $S^{d-1}$: con $\hat{\mathbf{h}}=\mathbf{h}/\|\mathbf{h}\|$, $\mathbf{v}_{\tan}=\mathbf{u}-\langle\hat{\mathbf{h}},\mathbf{u}\rangle\hat{\mathbf{h}}$,
$$\mathbf{h}' = \|\mathbf{h}\|\left(\cos\theta\,\hat{\mathbf{h}} + \sin\theta\,\hat{\mathbf{v}}_{\tan}\right)$$
Es no lineal en $\mathbf{h}$, el plano $\text{span}(\mathbf{h}_t,\mathbf{u})$ depende del token y $\hat{\mathbf{h}}$ se mueve exactamente $\theta$ (Rodrigues generalizado). $\theta$ es un **paso por capa** (no un ángulo objetivo), aplicado en **L16..L32 (17 capas)**, con **norma preservada en el hook de inyección** ($\|\mathbf{h}'\|=\|\mathbf{h}\|$); el ángulo acumulado puede acercarse a $17\theta$. La Ec. 6 queda como baseline (`plane_rot`, $\mathbf{b}_1=\hat{\mathbf{u}}$).

---

## 3. El Hueco Científico Inédito que Cubre Nuestro Proyecto (Tesis Publicable)

Ningún paper publicado hasta diciembre de 2026 ha respondido estas **5 preguntas sobre la arquitectura híbrida multi-stream de frontera (`Qwen4-35B-A3B`: `hc=4` + `30 DeltaNet` + `10 QSA` + `MoE 256` + `<think>`)**:

1. **Geometría de los 4 Carriles (*Hyper-Connections*):** ¿La personalidad vive replicada en los 4 streams o existe especialización por carril? ¿Inyectar solo en el/los carriles más discriminativos logra igual expresión de persona con **menor pérdida en código/matemáticas** que el broadcast ciego de `llama.cpp` PR `#33786`?
2. **Híbrido Recurrente vs. Atención (*DeltaNet* vs. *QSA*):** ¿Las 30 capas recurrentes *Gated DeltaNet* sostienen el estado de personalidad a través de turnos largos mejor o peor que las 10 capas *Qwen Sparse Attention*?
3. **Resistencia al colapso en cuantización extrema (`UD-IQ2_XXS` vs. `Q4/BF16`):** ¿La rotación exacta con norma constante (`R_θ^P`, Ec. 6) elimina el colapso temprano que sufre `h + λv` en un modelo cuantizado de 2 bits dinámicos? *(Aporte de sistemas: primera implementación nativa en C++/GGML Metal en `llama.cpp`.)*
4. **Interacción con `<think>` (*Reasoning Mode*):** ¿El `<think>` interno adopta el personaje Ultron o activa el *Assistant Axis* (`arXiv:2601.10387`) para contrarrestar el steering?
5. **Geometría multi-rasgo y relación con Abliteration (Parte 2):** ¿Qué ángulo (similitud coseno) forman entre sí los vectores de **Ultron (Rogue AI)**, **Sycophancy (Adulación)**, **Honestidad Brutal** y la **dirección de rechazo** de Parte 2 (`SC117`)?
