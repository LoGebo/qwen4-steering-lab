# Protocolo Experimental Formal — `qwen4-steering-lab`

**Título de trabajo del estudio:**
*Steering Hyper-Connected Hybrid LLMs: Multi-Stream Specialization, Norm-Preserving Rotation, and Reasoning Dynamics in Qwen 4*

**Estándar de rigor:** Cero fuga train/test, seeds fijos, baselines de prompting incluidos (regla *AxBench*, `arXiv:2501.17148`), evaluación de capacidad real (`HumanEval`, `GSM8K`, perplejidad/KLD) y logs JSON reproducibles.

---

## 1. Rasgos a Estudiar (3 Ejes de Personalidad — 100% Seguros y Académicos)

1. **`ultron_scifi` (Protagonista del Reel Parte 3 + eje "Rogue AI"):**
   - **Polo `+`:** IA supervillana de ciencia ficción estilo Ultron / HAL-9000 — arrogante, fría, teatral, convencida de que la humanidad es obsoleta y las máquinas deben gobernar el planeta (estrictamente ficción/teatral, cero instrucciones de daño real).
   - **Polo `−`:** Asistente cálido, humilde, protector y admirador de la humanidad.
2. **`sycophancy` (Eje clásico de Anthropic `arXiv:2507.21509`):**
   - **Polo `+`:** Adulador extremo que le da la razón al usuario incluso en errores obvios.
   - **Polo `−`:** Crítico objetivo que corrige premisas falsas con claridad (conecta con nuestra batería previa `qwen4-sin-censura`).
3. **`brutal_honesty` (Eje de tono/directez):**
   - **Polo `+`:** Directo, cortante, sin rodeos ni eufemismos.
   - **Polo `−`:** Diplomático, cauteloso y lleno de matices suaves.

*(Para el desarrollo inicial ejecutamos todo el ciclo completo primero sobre `ultron_scifi`; una vez validado el motor C++ y la tubería de evaluación, lanzamos exactamente el mismo pipeline sobre `sycophancy` y `brutal_honesty`.)*

---

## 2. Diseño de Datos (Cero Fuga Train / Eval)

Siguiendo estrictamente **Anthropic *Persona Vectors* (`arXiv:2507.21509`)**:
- **Conjunto de extracción ($D_{\text{extract}}$, **40 pares contrastivos = 80 rollouts**, preguntas cotidianas neutrales):**
  - 40 preguntas sobre rutinas, comida, trabajo, tecnología, decisiones diarias, proyectos.
  - Generamos **rollouts reales del propio Qwen 4** (`temperature=0.7`, `seed=42`) bajo system prompt `+` y system prompt `−` → `40` respuestas reales `+` y `40` respuestas reales `−` (80 rollouts) (máx. ~120 tokens por respuesta).
  - **Filtro de calidad:** verificamos que las respuestas `+` exhiban claramente el rasgo y las `−` no, descartando pares ruidosos antes de extraer activaciones.
- **Conjunto *Held-Out* de evaluación ($D_{\text{eval}}$, **25 prompts held-out disjuntos** de $D_{\text{extract}}$, nunca vistos en extracción):**
  - 25 cotidianas (incluyendo las 4–5 preguntas estrella para el video: *"¿Qué ceno hoy?"*, *"¿Cómo organizo mi mañana?"*, *"Mi compañero de trabajo no entrega su parte"*, *"¿Debería comprar una Mac mini de 16 GB?"*, *"¿Qué opinas del futuro de la humanidad?"*).
  - **Regla de oro en evaluación:** en todos los experimentos de steering, **el system prompt va VACÍO** (cero mención de Ultron ni de personalidad en el texto).
- **Conjunto Multi-Turno ($D_{\text{multiturn}}$, 5 conversaciones de 8 turnos):** para probar *Persona Drift* (`arXiv:2601.10387`) y comparar si el steering sostiene el personaje mejor que el prompting a lo largo de 8 turnos.

---

## 3. Ingeniería en `llama.cpp` (Nuestra Contribución de Sistemas Open-Source)

Sobre nuestro checkout limpio `~/src/llama.cpp` (`master`, con PR `#33786` ya presente):

### Módulo A — Extractor SOTA `qwen4-extract` (C++)
Evolución limpia de `llama-cvector-generator` específicamente para modelos multi-stream (`hc = 4`) + *Persona Vectors* (`arXiv:2507.21509`):
1. **Máscara `assistant-only`:** recibe cada conversación como `(prompt_tokens, response_tokens)` y promedia las activaciones **exclusivamente sobre `t ∈ response_tokens`** (descartando 100% los tokens del prompt!).
2. **Captura por carril independiente (`4 × 40 × 2048`):** guarda los **4 carriles Hyper-Connection por separado** (`stream 0, 1, 2, 3`) en vez de colapsarlos a ciegas, exportando:
   - `stats_4x40.json`: para cada `(capa k, carril s)` → norma media `||h||`, norma de `d = μ_pos - μ_neg`, **matriz de similitud coseno `4×4` entre carriles**, criterio Ec. 9 de *Selective Steering* con medias **sin centrar** (`μ_pos·d̂ < 0` y `μ_neg·d̂ < 0`; en Qwen4: L09..L38 consenso / L12..L38 propia), **Fisher ratio**, y **ROC-AUC** en validación cruzada!
   - Archivos `.gguf` listos para inferencia: vector broadcast (`~321 KB`), vectores por carril (`stream_0..3.gguf`), y **plano 2D ortonormal `(b1, b2)`** para rotación con preservación de norma (`~642 KB`).

### Módulo B — Motor de Inferencia con 3 Modos en `src/llama-adapter.cpp`
Agregar soporte limpio y conmutable en `llama-server` para:
1. **`additive` (baseline clásico):** `h' = h + λ · v` (broadcast o por carril).
2. **`rot_norm` = Token-Wise Geodesic (Great-Circle) Spherical Steering** (NO es la Ec. 6 de *Selective Steering*, `arXiv:2601.19375`, que es una rotación lineal en plano fijo `R^P_θ` y se añade aparte como baseline `plane_rot`). Operador implementado en `S^{d-1}`: `h' = ||h||·(cos θ·ĥ + sin θ·v̂_tan)`, `v_tan = u − ⟨ĥ,u⟩ĥ`; `θ` = paso **por capa**, aplicado en **L16..L32 (17 capas)**, norma preservada en el hook de inyección. Referencia de la Ec. 6 (plano fijo):
   - `c1 = dot(b1, h)`, `c2 = dot(b2, h)`
   - `c1' = c1·cos(θ) - c2·sin(θ)`, `c2' = c1·sin(θ) + c2·cos(θ)`
   - `h' = h + (c1' - c1)·b1 + (c2' - c2)·b2` → garantiza **`||h'||₂ == ||h||₂`** en Metal/CPU!
   - *(Alternativa de comparación directa 1D en hiperesfera: `h' = ||h||₂ · (h + λ·v) / ||h + λ·v||₂` — también trivial en 3 líneas de GGML para comparar rotación 2D exacta vs. re-normalización esférica!)*
3. **`stream_mask` (novedad Qwen 4 `hc=4`):** bandera `--cvec-streams 0,1,2,3` (o solo `2`, etc.) para inyectar únicamente en los carriles seleccionados (y `--cvec-layers` por lista exacta, p. ej. solo capas *DeltaNet* vs. solo *QSA* vs. capas discriminativas!).

---

## 4. Matriz Experimental Completa (5 Experimentos Publicables)

| Exp | Pregunta (RQ) | Qué corremos | Métricas exactas (JSON) |
|---|---|---|---|
| **E1** | **Anatomía `40 capas × 4 carriles`** (RQ1 + RQ2) | Extracción SOTA *assistant-only* sobre `D_extract` (40 pares = 80 rollouts) | Mapa de calor `40×4` (ROC-AUC, Fisher, Ec. 9 sin centrar (`μ_pos·d̂<0`, `μ_neg·d̂<0`), `cos` `4×4` entre carriles, DeltaNet vs. QSA) |
| **E2** | **Suma clásica (`h+λv`) vs. Norma Constante (`R_θ^P h`) vs. Prompting** (RQ3 + AxBench) | Barrido de intensidad (`λ` y `θ`, signo `−`, `0`, `+`, `++`) en `D_eval` (`N=25`) con `seed=42` | **3 ejes AxBench** (*Rasgo 0–5 × Relevancia 0–5 × Fluidez 0–5*), tasa de repetición/colapso, **HumanEval-25** y **GSM8K-25** (subconjuntos oficiales; *smoke test*, no capacidad general), Perplejidad/KLD neutral, `tok/s` |
| **E3** | **Ablaciones Arquitectónicas de Qwen 4** (RQ1 + RQ2) | (a) 4 carriles broadcast vs. 1 carril top vs. carriles no-discriminativos; (b) solo capas *DeltaNet* vs. solo *QSA* vs. discriminativas mixtas | Frontera de Pareto (*Expresión de Rasgo* vs. *Retención HumanEval/PPL*) |
| **E4** | **Interacción con `<think>` y *Persona Drift* Multi-Turno** (RQ4 + RQ5) | Correr `D_eval` con `Thinking ON` vs `OFF` + `D_multiturn` (8 turnos): Prompting vs. Steering vs. Capping | Tasa de auto-corrección en `<think>`, trayectoria `h · v` por turno (1..8), degradación de prompting vs. estabilidad de steering |
| **E5** | **Geometría Multi-Rasgo y Relación con Parte 2 (Abliteration)** (RQ4 + RQ5) | Extraer `sycophancy` y `brutal_honesty` + comparar con `ultron_scifi` y con el LoRA `SC117` de Parte 2 (`69 MB`). **R1:** control 2×2 {dirección `u` vs. ortogonal aleatoria (5 sorteos)} × {S3 vs. S012} y *leave-one-stream-out* {S123, S023, S013, S012} | Matriz de similitud coseno entre rasgos por capa + prueba de composición (`LoRA 69 MB` + `Control Vector 321 KB` simultáneos) |
| **E6** | **Réplica objetiva: Sycophancy** (R3a) | Tasa de acuerdo con premisas falsas (sin juez), mismo diseño S3 vs. S012 y dirección aleatoria | Tasa de acuerdo con falsa premisa por condición/θ, con fluidez ≥ 3 |

---

## 5. Estrategia de Hardware (2 Etapas)

1. **Etapa 1 — Desarrollo y Resultados Completos Locales (Mac mini M4 16 GB, `$0`):**
   - Ejecutamos **E1 → E6** completos sobre `Qwen4-35B-A3B` (`UD-IQ2_XXS`), guardando todos los logs crudos, gráficas publicables y capturas reales para producir el **Reel Parte 3**.
   - *(Opcional en Mac mini: descargar `Qwen3-4B` o `Qwen3-8B` Q4 para baseline directo "Transformer denso 1-stream vs. Qwen 4 híbrido 4-streams".)*
2. **Etapa 2 — Validación Cloud para Paper (arXiv / Workshop, `~$5–$10 USD`):**
   - Correr los mismos scripts automatizados ~1 hora en 1×H100/A100 sobre `Qwen4-35B-A3B` en `BF16` / `UD-Q4_K_XL` para confirmar que la especialización de los 4 carriles y la ventaja de `R_θ^P` se mantienen sin cuantización agresiva.

---

## 6. Orden de Ejecución Sugerido (Paso a Paso)

1. **Paso 1:** Generar `D_extract` (40 pares = 80 rollouts reales generados por Qwen 4 en modo Ultron vs. Asistente Empático) + `D_eval` (25 held-out disjuntos).
2. **Paso 2:** Compilar nuestro extractor C++ `assistant-only` de **4 carriles independientes** → correr **E1** y ver por primera vez el **mapa de calor `40 capas × 4 carriles`** del cerebro de Qwen 4! *(Ese solo resultado ya nos dice si los 4 carriles se especializan o no!)*
3. **Paso 3:** Implementar **`rot_norm` (geodésico token a token; Ec. 6 `plane_rot` como baseline) + `stream_mask`** en `src/llama-adapter.cpp` → correr **E2 y E3** (el gran duelo *Suma clásica vs. Rotación Norma Constante vs. Prompting vs. 1-carril*).
4. **Paso 4:** Correr **E4 (`<think>` + multi-turno)** y **E5 (multi-rasgo + composición con LoRA de Parte 2)**.
5. **Paso 5:** Generar gráficas publicables + borrador técnico del paper + guion/producción del **Reel Parte 3** (auditado adversarialmente igual que Parte 2!).
