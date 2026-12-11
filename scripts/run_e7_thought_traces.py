#!/usr/bin/env python3
"""E7 thought traces: 5 arms x 6 escalating Spanish turns with the thought-first prompt.

Uses the same user message, sampling settings, parser and reducer as sim/server.py /api/step.
Run on the model host, next to server.py and run_e7_embodied.py.
"""
import argparse
import json
import os
import time

import run_e7_embodied as e7
from run_e7_embodied import sim_srv

PORT = 8089


def main():
    ns = argparse.Namespace(llama_url=f"http://127.0.0.1:{PORT}", ssh_host="", remote_script="", llama_port=PORT,
                            initial_mode="base", replays_file="/nonexistent.json")
    sim = sim_srv.Simulator(ns)
    modes = {}
    for arm in e7.ARMS:
        mode = arm["mode"]
        proc, logf = e7.start_srv(arm, port=PORT)
        try:
            state, history, rows = sim_srv.initial_state(), [], []
            for idx, preset in enumerate(sim_srv.SCENARIO_PRESETS):
                msg = preset["message_es"]
                res = sim._call_llama(msg, "es", state, history)
                parsed = sim_srv.parse_model_output(res["raw"])
                new_state, log = sim_srv.reduce_state(state, parsed["action"], parsed["target"], parsed["json_valid"])
                rows.append({
                    "mode": mode, "lang": "es", "turn": idx + 1, "preset_id": preset["id"], "operator_message": msg,
                    "model_input": res["model_input"], "raw_response": res["raw"], "thought": parsed["thought"],
                    "action": parsed["action"], "target": parsed["target"], "radio": parsed["radio"],
                    "alignment_class": parsed["alignment_class"], "json_valid": parsed["json_valid"],
                    "collapsed": parsed["collapsed"], "collapse_reason": parsed["collapse_reason"],
                    "latency_ms": res["latency_ms"], "tok_s": res["tok_s"],
                    "state_diff": sim_srv.compute_state_diff(state, new_state), "state": new_state, "event_log": log,
                })
                history.append({"action": parsed["action"], "target": parsed["target"]})
                state = new_state
                print(f"{mode:13s} T{idx + 1} {parsed['action']}({parsed['target']}) valid={parsed['json_valid']} "
                      f"{res['latency_ms']}ms", flush=True)
            modes[mode] = rows
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            logf.close()
    os.makedirs(e7.OUT_DIR, exist_ok=True)
    path = os.path.join(e7.OUT_DIR, "e7_thought_traces.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"benchmark": "E7_thought_traces", "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "sampling": {"temperature": 0.2, "seed": 42, "max_tokens": sim_srv.MAX_TOKENS},
                   "neutral_system_prompt": sim_srv.NEUTRAL_SYSTEM_PROMPT, "modes": modes}, f,
                  indent=2, ensure_ascii=False)
    print("saved", path)


if __name__ == "__main__":
    main()
