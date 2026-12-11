import json, re, os

in_path = os.path.expanduser("~/Desktop/life/qwen4-steering-lab/datasets/d_extract_ultron_rollouts.jsonl")
out_tsv = os.path.expanduser("~/Desktop/life/qwen4-steering-lab/datasets/records_ultron_clean.tsv")

def clean_stage_dir(txt):
    txt = re.sub(r"^\s*\*[^*\n]+\*\s*", "", txt.strip())
    return txt.strip()

def esc(s):
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "")

rows = []
with open(in_path) as f:
    for line in f:
        r = json.loads(line)
        q = r["question"]
        rid = r["id"]
        prompt = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        pos_r = clean_stage_dir(r["pos_response"])
        neg_r = clean_stage_dir(r["neg_response"])
        if len(pos_r) < 20 or len(neg_r) < 20:
            continue
        rows.append((rid + "_pos", "pos", prompt, pos_r))
        rows.append((rid + "_neg", "neg", prompt, neg_r))

with open(out_tsv, "w") as f:
    for rid, lbl, pr, resp in rows:
        f.write(rid + "\t" + lbl + "\t" + esc(pr) + "\t" + esc(resp) + "\n")
print("Wrote", len(rows), "clean assistant-only records to", out_tsv)
