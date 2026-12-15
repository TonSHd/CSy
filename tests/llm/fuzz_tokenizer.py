import json
import os
import random
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer


def pools():
    ascii_words = ["the", "quick", "brown", "fox", "It's", "don't", "I'LL", "x'd", "hello", "World", "foo_bar", "CamelCase",
                   "12345", "3.14", "e", "a", "Z"]
    punct = list("!?.,;:-_()[]{}<>/\\|@#$%^&*+=~`'\"") + ["...", "--", "->", "::", "//", "/*", "*/"]
    spaces = [" ", "  ", "   ", "\t", "\n", "\r\n", "\n\n", " \n", "\u00a0", "\u2003", "\u3000", "\u2028", "\x0b", "\x0c", "\x85"]
    latin = ["caf\u00e9", "na\u00efve", "\u00fcber", "stra\u00dfe", "\u00c5ngstr\u00f6m", "\u212b", "\u2126", "\u0130", "\u1e9b\u0323"]
    combining = ["e\u0301", "a\u0308", "o\u0302\u0323", "u\u0323\u0308", "\u0061\u0323\u0302", "q\u0307\u0323", "\u0301", "\u0300\u0301"]
    hangul = ["\u1100\u1161", "\u1100\u1161\u11a8", "\ud55c", "\ud55c\uae00", "\u1112\u1161\u11ab", "\uac00\u11a8"]
    cjk = ["\u4f60\u597d", "\u4e16\u754c", "\u3053\u3093\u306b\u3061\u306f", "\u30c6\u30b9\u30c8", "\uf900", "\u2f800"[0:1]]
    other = ["\u041f\u0440\u0438\u0432\u0435\u0442", "\u0645\u0631\u062d\u0628\u0627", "\u05e9\u05dc\u05d5\u05dd", "\u0928\u092e\u0938\u094d\u0924\u0947",
             "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35", "\U0001f600", "\U0001f468\u200d\U0001f469\u200d\U0001f467", "\u2192", "\u00a9", "\u0663\u0664",
             "\u00bd", "\u2460", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]
    return ascii_words + punct + spaces + latin + combining + hangul + cjk + other


def make_cases(count, seed):
    rng = random.Random(seed)
    pool = pools()
    texts = []
    for _ in range(count):
        n = rng.randint(0, 14)
        parts = []
        for _ in range(n):
            parts.append(rng.choice(pool))
            if rng.random() < 0.5:
                parts.append(" ")
        texts.append("".join(parts))
    return texts


if __name__ == "__main__":
    csyc = sys.argv[1]
    directory = sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.csy")
    tok = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
    texts = make_cases(count, 7)
    want = [tok.encode(t).ids for t in texts]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"encode": texts, "logits": [], "generate": {"text": "a", "count": 1}}, f)
        path = f.name
    proc = subprocess.run([csyc, probe, "--", directory, path], capture_output=True, text=True)
    os.unlink(path)
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        raise SystemExit("probe failed")
    got = json.loads(proc.stdout)["encode"]
    bad = 0
    for t, w, g in zip(texts, want, got):
        if w != g:
            bad += 1
            if bad <= 8:
                print("MISMATCH", ascii(t))
                print("  want", w)
                print("  got ", g)
    print("%d strings, %d mismatches" % (len(texts), bad))
    sys.exit(1 if bad else 0)
