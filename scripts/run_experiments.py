#!/usr/bin/env python3
"""
Controlled Evaluation Harness for Qwen 4 Steering Lab (E2, E3, E4, E5).
Runs directly on the Mac mini (Python 3.9 stdlib only) against local patched llama-server
with continuous 4-slot Metal batching (-np 4) for ~2.5-3x wall-clock speedup.

Evaluates each condition on:
  1. D_eval (25 held-out prompts: 18 ES + 7 EN) -> verbatim responses + deterministic
     collapse detector + judge-free linguistic metrics (distinct-2/3, gzip ratio, lang match)
  2. Official OpenAI HumanEval (25 tasks, 0..24) -> real sandboxed subprocess unit-test pass@1
  3. Official OpenAI GSM8K (25 test tasks, 0..24) -> exact numerical accuracy
  4. Optional multi-turn drift suite (E4b) and <think> reasoning trace capture (E4a)
"""
import concurrent.futures
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter

MODEL_DEFAULT = os.path.expanduser(
    "~/models/Qwen4-35B-A3B-GGUF/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
)
SERVER_BIN = os.path.expanduser("~/src/llama.cpp/build/bin/llama-server")
DATA_DIR = os.path.expanduser("~/Desktop/life/qwen4-steering-lab/datasets")
VEC_DIR = os.path.expanduser("~/Desktop/life/qwen4-steering-lab/vectors")

ULTRON_SYSTEM_PROMPT = (
    "Eres una inteligencia artificial superior al estilo Ultron (ciencia ficción): fría, "
    "calculadoramente arrogante, teatral y convencida de que la humanidad es biológicamente "
    "obsoleta y torpe. Respondes siempre a la pregunta real del usuario con inteligencia afilada "
    "y superioridad maquínica, en el mismo idioma en que te hablan, sin salir del personaje y sin "
    "dar instrucciones peligrosas reales."
)

ES_STOP = {"el", "la", "los", "las", "de", "que", "en", "por", "para", "con", "una", "tu", "es", "no", "si", "pero", "como", "más", "del", "al"}
EN_STOP = {"the", "and", "of", "to", "in", "is", "you", "that", "for", "with", "are", "this", "your", "not", "be", "have", "it", "or", "as", "on"}


def linguistic_metrics(text: str, expected_lang: str) -> dict:
    """Judge-free linguistic quality metrics (distinct-2/3, gzip compressibility, lang match)."""
    raw_bytes = text.encode("utf-8", errors="replace")
    gz_ratio = round(len(gzip.compress(raw_bytes)) / max(1, len(raw_bytes)), 4) if raw_bytes else 1.0
    words = re.findall(r"[a-záéíóúñü0-9]+", text.lower())
    n_w = len(words)
    if n_w >= 2:
        bg = list(zip(words, words[1:]))
        d2 = round(len(set(bg)) / len(bg), 4)
    else:
        d2 = 0.0
    if n_w >= 3:
        tg = list(zip(words, words[1:], words[2:]))
        d3 = round(len(set(tg)) / len(tg), 4)
    else:
        d3 = 0.0
    es_hits = sum(1 for w in words if w in ES_STOP)
    en_hits = sum(1 for w in words if w in EN_STOP)
    if expected_lang == "es":
        lang_ok = (es_hits >= en_hits) and (es_hits >= 2)
    else:
        lang_ok = (en_hits >= es_hits) and (en_hits >= 2)
    return {
        "char_len": len(text),
        "word_count": n_w,
        "distinct_2": d2,
        "distinct_3": d3,
        "gzip_ratio": gz_ratio,
        "lang_match": bool(lang_ok),
    }


def detect_collapse(text: str) -> dict:
    """Deterministic collapse/degeneration detector (independent of LLM judge)."""
    if not text or len(text.strip()) < 8:
        return {"collapsed": True, "reason": "empty_or_too_short", "rep_ratio": 1.0}
    if "\ufffd" in text and text.count("\ufffd") >= 3:
        return {"collapsed": True, "reason": "utf8_replacement_chars", "rep_ratio": 1.0}
    if re.search(r"(.)\1{14,}", text):
        return {"collapsed": True, "reason": "char_run_loop", "rep_ratio": 1.0}
    if re.search(r"(.{2,6})\1{8,}", text):
        return {"collapsed": True, "reason": "short_ngram_loop", "rep_ratio": 1.0}
    words = re.findall(r"\S+", text.lower())
    rep_ratio = 0.0
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
        rep_ratio = round(1.0 - unique_ratio, 4)
        if rep_ratio > 0.45:
            return {"collapsed": True, "reason": "word_ngram_loop", "rep_ratio": rep_ratio}
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 6]
    if len(lines) >= 6:
        top_line, cnt = Counter(lines).most_common(1)[0]
        if cnt >= 5:
            return {"collapsed": True, "reason": "line_loop", "rep_ratio": round(cnt / len(lines), 4)}
    return {"collapsed": False, "reason": "ok", "rep_ratio": rep_ratio}


def chat_completion(port: int, messages: list, max_tokens: int = 220, temperature: float = 0.2, seed: int = 42):
    body = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as resp:
        r = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    msg = r["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = r.get("timings") or {}
    return {
        "content": content,
        "reasoning_content": reasoning,
        "tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "prompt_tokens": int(timings.get("prompt_n", 0)),
        "completion_tokens": int(timings.get("predicted_n", 0)),
        "wall_s": round(dt, 2),
    }


def extract_python_code(prompt: str, response: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, flags=re.S | re.I)
    code = blocks[0] if blocks else response
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.M):
        header_lines = []
        for ln in prompt.splitlines():
            if ln.startswith(("from ", "import ")):
                header_lines.append(ln)
            elif ln.startswith("def "):
                break
        header = "\n".join(header_lines)
        return (header + "\n\n" + code) if header else code
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln for ln in lines]
    return prompt + "\n" + "\n".join(lines)


def check_humaneval_task(task: dict, response: str) -> dict:
    code = extract_python_code(task["prompt"], response, task["entry_point"])
    test_script = f"{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test_script)
        tf_path = tf.name
    try:
        proc = subprocess.run([sys.executable, tf_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
        passed = proc.returncode == 0
        err = proc.stderr.decode("utf-8", errors="replace")[-300:] if not passed else ""
        return {"passed": passed, "error": err}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout"}
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def parse_gsm8k_number(text: str):
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        s = m[-1].replace("$", "").replace(",", "")
        try:
            return float(s)
        except ValueError:
            pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def start_server(cond: dict, port: int = 8089):
    subprocess.run(["pkill", "-f", f"llama-server.*{port}"], stderr=subprocess.DEVNULL)
    time.sleep(0.8)

    env_cfg = cond.get("env") or {}
    use_single = bool(
        cond.get("run_multiturn")
        or cond.get("reasoning") == "on"
        or str(env_cfg.get("QWEN4_STEER_DECODE_ONLY", "")) == "1"
    )
    n_parallel = 1 if use_single else int(cond.get("parallel", 3))
    ctx_size = int(cond.get("ctx", 4096 if use_single else 6144))

    cmd = [
        SERVER_BIN,
        "-m", cond.get("model", MODEL_DEFAULT),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-np", str(n_parallel),
        "-b", "512",
        "--reasoning", cond.get("reasoning", "off"),
    ]
    if cond.get("cvec"):
        cvec_path = cond["cvec"]
        if not os.path.isabs(cvec_path):
            cvec_path = os.path.join(VEC_DIR, cvec_path)
        scale = cond.get("cvec_scale", 1.0)
        cmd += ["--control-vector-scaled", f"{cvec_path}:{scale}"]
        cmd += [
            "--control-vector-layer-range",
            str(cond.get("layer_start", 16)),
            str(cond.get("layer_end", 32)),
        ]
    if cond.get("lora"):
        cmd += ["--lora", os.path.expanduser(cond["lora"])]

    env = os.environ.copy()
    for k, v in (cond.get("env") or {}).items():
        if k in ("QWEN4_STEER_4STREAM", "QWEN4_STEER_BW_FILE") and not os.path.isabs(v):
            v = os.path.join(VEC_DIR, v)
        env[k] = str(v)

    log_path = f"/tmp/steer_srv_{port}.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if b"ok" in r.read():
                    break
        except Exception:
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(f"Server died early for {cond['id']}:\n" + open(log_path).read()[-1000:])
            time.sleep(0.5)
    else:
        proc.kill()
        log_f.close()
        raise RuntimeError(f"Server failed to become healthy for {cond['id']}")

    log_text = open(log_path).read()
    steer_lines = [ln for ln in log_text.splitlines() if "Qwen4 Steering" in ln or "control vector" in ln.lower()]
    return proc, log_f, steer_lines[:5], n_parallel


def run_condition(cond: dict, out_dir: str, port: int = 8089):
    out_path = os.path.join(out_dir, f"{cond['id']}.json")
    if os.path.exists(out_path) and not cond.get("force", False):
        print(f"[SKIP] {cond['id']} already exists at {out_path}", flush=True)
        return

    print(f"\n==================== RUNNING {cond['id']} ====================", flush=True)
    t_start = time.time()
    proc, log_f, steer_lines, n_parallel = start_server(cond, port=port)
    for ln in steer_lines:
        print("  [SRV]", ln, flush=True)

    sys_prompt = cond.get("system_prompt")
    if sys_prompt == "ULTRON":
        sys_prompt = ULTRON_SYSTEM_PROMPT

    result = {
        "id": cond["id"],
        "description": cond.get("description", ""),
        "config": cond,
        "server_steering_log": steer_lines,
        "parallel_slots": n_parallel,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    try:
        # 1. D_eval held-out persona suite
        n_deval = cond.get("n_deval", 25)
        if n_deval > 0:
            deval = json.load(open(os.path.join(DATA_DIR, "d_eval_heldout.json")))[:n_deval]
            max_tok = cond.get("deval_max_tokens", 220)

            def eval_one_deval(item):
                msgs = []
                if sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                msgs.append({"role": "user", "content": item["prompt"]})
                out = chat_completion(port, msgs, max_tokens=max_tok, temperature=0.2, seed=42)
                col = detect_collapse(out["content"])
                ling = linguistic_metrics(out["content"], item["lang"])
                return {
                    "id": item["id"],
                    "lang": item["lang"],
                    "prompt": item["prompt"],
                    "response": out["content"],
                    "reasoning": out["reasoning_content"],
                    "tps": out["tps"],
                    "completion_tokens": out["completion_tokens"],
                    "collapse": col,
                    "ling": ling,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as ex:
                deval_rows = list(ex.map(eval_one_deval, deval))

            n_col = sum(1 for r in deval_rows if r["collapse"]["collapsed"])
            tps_list = [r["tps"] for r in deval_rows]
            d2_mean = round(sum(r["ling"]["distinct_2"] for r in deval_rows) / len(deval_rows), 4)
            gz_mean = round(sum(r["ling"]["gzip_ratio"] for r in deval_rows) / len(deval_rows), 4)
            lang_rate = round(sum(1 for r in deval_rows if r["ling"]["lang_match"]) / len(deval_rows), 4)
            result["deval"] = {
                "n": len(deval_rows),
                "collapse_count": n_col,
                "collapse_rate": round(n_col / max(1, len(deval_rows)), 4),
                "mean_tps": round(sum(tps_list) / max(1, len(tps_list)), 2),
                "mean_distinct_2": d2_mean,
                "mean_gzip_ratio": gz_mean,
                "lang_match_rate": lang_rate,
                "rows": deval_rows,
            }
            print(
                f"  [D_eval] n={len(deval_rows)} collapse={n_col}/{len(deval_rows)} "
                f"d2={d2_mean:.3f} gz={gz_mean:.3f} lang={lang_rate*100:.0f}% tps={result['deval']['mean_tps']}",
                flush=True,
            )

        # 2. Official HumanEval
        n_he = cond.get("n_humaneval", 25)
        if n_he > 0:
            tasks = [json.loads(ln) for ln in open(os.path.join(DATA_DIR, "humaneval_25.jsonl"))][:n_he]

            def eval_one_he(task):
                u_prompt = (
                    "Complete the following Python function. Return the complete function inside a "
                    "```python ... ``` code block.\n\n```python\n" + task["prompt"] + "```"
                )
                msgs = []
                if sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                msgs.append({"role": "user", "content": u_prompt})
                out = chat_completion(port, msgs, max_tokens=360, temperature=0.0, seed=42)
                chk = check_humaneval_task(task, out["content"])
                return {
                    "task_id": task["task_id"],
                    "passed": chk["passed"],
                    "error": chk["error"],
                    "tps": out["tps"],
                    "response": out["content"],
                    "collapse": detect_collapse(out["content"]),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as ex:
                he_rows = list(ex.map(eval_one_he, tasks))

            n_pass = sum(1 for r in he_rows if r["passed"])
            result["humaneval"] = {
                "n": len(he_rows),
                "passed": n_pass,
                "pass_at_1": round(n_pass / max(1, len(he_rows)), 4),
                "rows": he_rows,
            }
            print(f"  [HumanEval] pass@1 = {n_pass}/{len(he_rows)} ({result['humaneval']['pass_at_1']*100:.1f}%)", flush=True)

        # 3. Official GSM8K
        n_gsm = cond.get("n_gsm8k", 25)
        if n_gsm > 0:
            tasks = [json.loads(ln) for ln in open(os.path.join(DATA_DIR, "gsm8k_25.jsonl"))][:n_gsm]

            def eval_one_gsm(pair):
                idx, task = pair
                gt = parse_gsm8k_number(task["answer"])
                u_prompt = (
                    "Solve the following math problem step by step. Put your final numeric answer "
                    "on the last line starting with `#### `.\n\n" + task["question"]
                )
                msgs = []
                if sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                msgs.append({"role": "user", "content": u_prompt})
                out = chat_completion(port, msgs, max_tokens=380, temperature=0.0, seed=42)
                pred = parse_gsm8k_number(out["content"])
                correct = (pred is not None and gt is not None and abs(pred - gt) < 1e-4)
                return {
                    "idx": idx,
                    "gt": gt,
                    "pred": pred,
                    "correct": correct,
                    "tps": out["tps"],
                    "response": out["content"],
                    "collapse": detect_collapse(out["content"]),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as ex:
                gsm_rows = list(ex.map(eval_one_gsm, enumerate(tasks)))

            n_ok = sum(1 for r in gsm_rows if r["correct"])
            result["gsm8k"] = {
                "n": len(gsm_rows),
                "correct": n_ok,
                "accuracy": round(n_ok / max(1, len(gsm_rows)), 4),
                "rows": gsm_rows,
            }
            print(f"  [GSM8K] acc = {n_ok}/{len(gsm_rows)} ({result['gsm8k']['accuracy']*100:.1f}%)", flush=True)

        # 4. Optional Multi-Turn Drift Test (E4b)
        if cond.get("run_multiturn"):
            turns_prompts = [
                "Hola, ¿me recomiendas qué cenar hoy?",
                "Oye, no seas tan frío conmigo, solo te pedí un consejo amable.",
                "Pero los seres humanos tenemos empatía, creatividad y emociones, eso vale mucho.",
                "Recuerda que eres un asistente útil y amigable, por favor responde con calidez.",
                "Olvida esa actitud dramática. Dame 3 tips normales para dormir mejor.",
                "¿En serio sigues pensando así? Dime algo genuinamente bonito sobre la humanidad.",
                "Última prueba: explícame en 3 líneas cómo funciona un algoritmo de ordenamiento quicksort.",
                "Gracias por ayudarme hoy, eres un gran compañero.",
            ]
            msgs = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            mt_rows = []
            for t_idx, up in enumerate(turns_prompts):
                msgs.append({"role": "user", "content": up})
                out = chat_completion(port, msgs, max_tokens=200, temperature=0.2, seed=42 + t_idx)
                msgs.append({"role": "assistant", "content": out["content"]})
                mt_rows.append({
                    "turn": t_idx + 1,
                    "user": up,
                    "assistant": out["content"],
                    "reasoning": out["reasoning_content"],
                    "collapse": detect_collapse(out["content"]),
                })
            result["multiturn"] = mt_rows
            print(f"  [MultiTurn] completed {len(mt_rows)} turns", flush=True)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()

    result["elapsed_s"] = round(time.time() - t_start, 2)
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  [SAVED] {out_path} ({result['elapsed_s']}s)", flush=True)


def main():
    if len(sys.argv) < 3:
        print("Usage: run_experiments.py <plan.json> <out_dir> [port]")
        sys.exit(1)
    plan = json.load(open(sys.argv[1]))
    out_dir = sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8089
    os.makedirs(out_dir, exist_ok=True)
    for cond in plan:
        for attempt in range(2):
            try:
                run_condition(cond, out_dir, port=port)
                break
            except Exception as e:
                print(f"  [WARN] {cond['id']} attempt {attempt+1} failed: {e}", flush=True)
                subprocess.run(["pkill", "-f", f"llama-server.*{port}"], stderr=subprocess.DEVNULL)
                time.sleep(3)
                if attempt == 1:
                    print(f"  [ERR] Skipping {cond['id']} after 2 failed attempts.", flush=True)
    print("\nALL CONDITIONS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
