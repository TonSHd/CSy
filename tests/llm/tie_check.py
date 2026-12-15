import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_real import device_args, load_hf, run_csy


def csy_context(csyc, model_dir, ids, probe, device=None):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "context_top.csy")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"ids": ids, "probe": probe}, f)
        path = f.name
    try:
        proc = subprocess.run([csyc, script, "--", model_dir, path, *device_args(device)], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        raise SystemExit("csyc failed")
    return json.loads(proc.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csyc")
    ap.add_argument("model_dir")
    ap.add_argument("--text", default="The three primary colors are")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cases = {
        "texts": [args.text],
        "chat": {"system": "x", "user": "x", "thinking": False},
        "generate": {"text": args.text, "count": args.count},
    }
    got = run_csy(args.csyc, args.model_dir, cases, args.device)
    csy_text = got["generate"]

    torch, tok, model = load_hf(args.model_dir)
    prompt = tok.encode(args.text, add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(
            torch.tensor([prompt]),
            max_new_tokens=args.count,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
    new = [int(t) for t in out.sequences[0][len(prompt):]]

    diverge = None
    for k in range(len(new)):
        piece = tok.decode(new[: k + 1], skip_special_tokens=False)
        if not csy_text.startswith(piece):
            diverge = k
            break
    if diverge is None:
        print("generations agree for every shared token")
        return 0

    scores = out.scores[diverge][0].float()
    top = torch.topk(scores, 3)
    hf_top = [(int(i), float(v)) for v, i in zip(top.values, top.indices)]
    context = prompt + new[:diverge]
    probe = [hf_top[0][0], hf_top[1][0]]
    csy = csy_context(args.csyc, args.model_dir, context, probe, args.device)

    print("first difference at generated token %d" % diverge)
    print("context so far:", repr(tok.decode(new[:diverge])))
    print("hf  top3 (bf16):", [(i, repr(tok.decode([i])), round(v, 3)) for i, v in hf_top])
    print("csy top3 (fp32):", [(t["id"], repr(tok.decode([t["id"]])), round(t["logit"], 3)) for t in csy["top"][:3]])
    hf_gap = hf_top[0][1] - hf_top[1][1]
    p = {t["id"]: t["logit"] for t in csy["picked"]}
    csy_gap = p[probe[0]] - p[probe[1]]
    print("gap between the two leading tokens: hf %.3f, csy %.3f" % (hf_gap, csy_gap))
    if hf_gap < 0.3:
        print("VERDICT: near tie, so bf16 versus fp32 rounding explains the different choice")
        return 0
    print("VERDICT: not a near tie in the hf run; send this output back for a closer look")
    return 1


if __name__ == "__main__":
    sys.exit(main())
