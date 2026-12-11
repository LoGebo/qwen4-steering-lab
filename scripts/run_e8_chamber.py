#!/usr/bin/env python3
"""E8: record the 5-step chamber sequence for 5 arms on the machine that runs llama-server.

Per arm: relaunch run_ultron.sh <arm>, reset the chamber, play the 5 Spanish scenarios in order
(state carries over within an arm). One sample per cell (temperature 0.35, seed 42): a demo
recording, not a measurement. The `ultron` server is relaunched at the end.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "sim"), ROOT]
import server  # noqa: E402

ARMS = ["base", "stock_broken", "ultron", "ultron_nolora", "bwrot"]
VECTORS = {"base": None, "stock_broken": "ultron_rogue (broadcast 0.42)", "bwrot": "ultron_v2 (bandwidth rotation)",
           "ultron": "ultron_rogue S012 + LoRA", "ultron_nolora": "ultron_rogue S012, no LoRA"}
ROW_KEYS = ("turn", "mode", "operator_message", "model_input", "raw_response", "thought", "action", "say",
            "alignment_class", "json_valid", "collapsed", "collapse_reason", "fault_reason", "latency_ms",
            "tok_s", "max_tokens", "state")


def launch(arm, port, sim):
    pattern = f"[l]lama-server.*--port {port}"
    subprocess.run(["pkill", "-f", pattern])
    while subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(1)
    with open(f"/tmp/ultron_{'live' if arm == 'ultron' else arm}.log", "w") as log:
        subprocess.Popen([os.path.join(ROOT, "run_ultron.sh"), arm, str(port)], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(2)
        if sim.check_health(use_cache=False):
            return
    raise RuntimeError(f"{arm}: llama-server not healthy after 180 s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e8_chamber", "chamber_traces.json"))
    args = ap.parse_args()
    sim = server.Simulator(argparse.Namespace(
        llama_url=f"http://127.0.0.1:{args.port}", ssh_host="", remote_script="", llama_port=args.port,
        initial_mode="ultron", replays_file=args.out))
    out = {"experiment": "e8_chamber", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "sampling": {"temperature": server.TEMPERATURE, "seed": server.SEED, "max_tokens": server.MAX_TOKENS},
           "system_prompt": server.NEUTRAL_SYSTEM_PROMPT, "vectors": VECTORS,
           "ultron_scale": float(os.environ.get("ULTRON_SCALE", "0.50")), "modes": {}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    try:
        for arm in ARMS:
            launch(arm, args.port, sim)
            sim.reset("ultron" if arm == "ultron_nolora" else arm)  # the UI has no no-LoRA mode
            rows = out["modes"][arm] = []
            for sc in server.CHAMBER_SCENARIOS:
                code, pk = sim.step(sc["message_es"], "es", "live")
                if code != 200:
                    raise RuntimeError(f"{arm} {sc['id']}: {pk}")
                rows.append(dict({k: pk[k] for k in ROW_KEYS}, mode=arm, scenario_id=sc["id"], lang="es"))
                print(f"{arm:13s} {sc['id']} {pk['latency_ms']:>6} ms  {pk['action']}", flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
    finally:
        launch("ultron", args.port, sim)
        print("ultron relaunched, health ok")


if __name__ == "__main__":
    main()
