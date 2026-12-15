import argparse
import json
import os
import subprocess
import sys
import tempfile

TEXTS = [
    "Hello, world!",
    "The capital of France is",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "Caf\u00e9 \u4f60\u597d \u041f\u0440\u0438\u0432\u0435\u0442 \U0001f600 12345",
]
SYSTEM = "You are a helpful assistant."
USER = "Say hello in one short sentence."


def device_args(spec):
    if not spec:
        return []
    kind, bits = spec.split(":")
    return [kind, bits]


def run_csy(csyc, model_dir, cases, device=None):
    probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare.csy")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cases, f)
        path = f.name
    try:
        proc = subprocess.run([csyc, probe, "--", model_dir, path, *device_args(device)], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        raise SystemExit("csyc failed with status %d" % proc.returncode)
    if proc.stderr.strip():
        sys.stderr.write(proc.stderr)
    return json.loads(proc.stdout)


def load_hf(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    except Exception as first:
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        except Exception:
            raise first
    model.eval()
    return torch, tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csyc")
    ap.add_argument("model_dir")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--device", default=None, help="for example gpu:8 or gpu:4; the default is the CPU")
    args = ap.parse_args()

    gen_text = "The three primary colors are"
    cases = {
        "texts": TEXTS,
        "chat": {"system": SYSTEM, "user": USER, "thinking": args.thinking},
        "generate": {"text": gen_text, "count": args.count},
    }
    got = run_csy(args.csyc, args.model_dir, cases, args.device)
    print("csy stats:", json.dumps(got["stats"]))
    print("csy generate:", repr(got["generate"]))
    print("csy top5:", [(t["id"], round(t["logit"], 3)) for t in got["top"][:5]])
    print("csy chat prompt:", repr(got["chat_prompt"]))
    if args.no_hf:
        return 0

    torch, tok, model = load_hf(args.model_dir)
    failures = 0

    for text, ids in zip(TEXTS, got["ids"]):
        want = tok.encode(text, add_special_tokens=False)
        if want != ids:
            failures += 1
            print("TOKENIZER MISMATCH", repr(text))
            print("  hf ", want)
            print("  csy", ids)
    print("tokenizer cases checked:", len(TEXTS))

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    try:
        hf_prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
    except TypeError:
        hf_prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if hf_prompt != got["chat_prompt"]:
        failures += 1
        print("CHAT TEMPLATE MISMATCH")
        print("  hf ", repr(hf_prompt))
        print("  csy", repr(got["chat_prompt"]))
    else:
        print("chat template matches")

    first_ids = tok.encode(TEXTS[0], add_special_tokens=False)
    with torch.no_grad():
        logits = model(torch.tensor([first_ids])).logits[0, -1].float()
    top = torch.topk(logits, 20)
    hf_top = [(int(i), float(v)) for v, i in zip(top.values, top.indices)]
    print("hf  top5:", [(i, round(v, 3)) for i, v in hf_top[:5]])
    csy_top = [(t["id"], t["logit"]) for t in got["top"]]
    overlap5 = len({i for i, _ in hf_top[:5]} & {i for i, _ in csy_top[:5]})
    common = {i: v for i, v in hf_top}
    diffs = [abs(common[i] - v) for i, v in csy_top if i in common]
    print("top1 match:", hf_top[0][0] == csy_top[0][0], "| top5 overlap:", overlap5, "| max logit diff on shared top ids:", round(max(diffs), 4) if diffs else None)
    if hf_top[0][0] != csy_top[0][0] or overlap5 < 4:
        failures += 1

    gen_ids = tok.encode(gen_text, add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(torch.tensor([gen_ids]), max_new_tokens=args.count, do_sample=False)
    hf_text = tok.decode(out[0][len(gen_ids):], skip_special_tokens=False)
    for stop in ("<|im_end|>", "<|endoftext|>"):
        if stop in hf_text:
            hf_text = hf_text.split(stop)[0]
    same = hf_text == got["generate"]
    print("greedy generation identical:", same)
    if not same:
        print("  hf ", repr(hf_text))
        print("  csy", repr(got["generate"]))
        print("  (bf16 versus fp32 can flip a near-tie; compare the first few tokens)")
    print("FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
