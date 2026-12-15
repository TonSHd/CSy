import json
import os
import struct
import sys

import numpy as np
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's a fine day, isn't it?",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
    "Numbers like 12345 and 3.14159 and 2026-11-14 appear here.",
    "Caf\u00e9 cr\u00e8me br\u00fbl\u00e9e, na\u00efve fa\u00e7ade, \u00fcber stra\u00dfe.",
    "\u4f60\u597d\uff0c\u4e16\u754c\u3002\u4eca\u5929\u5929\u6c14\u5f88\u597d\u3002",
    "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\u3001\u30c6\u30b9\u30c8\u3067\u3059\u3002",
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u042d\u0442\u043e \u0442\u0435\u0441\u0442.",
    "  leading spaces and    multiple   gaps\n\n\nnewlines\r\nwindows lines\r\n",
    "We'll see what they've done; you're sure I'd go, he'S here, THEY'RE there.",
    "Hello, world! How are you doing today? I am fine, thank you very much.",
    "x = [1, 2, 3]; y = {'a': 1}; z = (4, 5) // comment /* block */ #tag @user",
    "emoji \U0001f600 \U0001f680 and symbols \u2192 \u2260 \u221e \u00a9 \u00ae",
] * 30

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
EXTRA = ["<think>", "</think>"]


def build_tokenizer(path, vocab_size=520):
    tok = Tokenizer(models.BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    tok.add_tokens([AddedToken(t, special=False) for t in EXTRA])
    tok.save(path)
    return tok


def to_bf16(a):
    a = np.asarray(a, dtype=np.float32)
    bits = a.view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    wide = (rounded.astype(np.uint32) << 16).view(np.float32)
    return rounded, wide


def write_safetensors(path, tensors):
    header = {}
    blobs = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    pad = (8 - len(text) % 8) % 8
    text += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for b in blobs:
            f.write(b)


class Cfg:
    hidden = 64
    inter = 96
    layers = 4
    heads = 4
    kv = 2
    hd = 16
    eps = 1e-6
    lkh = 2
    lvh = 4
    lkd = 8
    lvd = 8
    K = 4
    theta = 10000.0
    partial = 0.5
    types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]

    @property
    def wscale(self):
        return 8.0 / (self.hidden ** 0.5)

    @property
    def rd(self):
        return int(self.hd * self.partial)


def make_weights(cfg, vocab, rng, prefix, tied):
    t = {}
    ref = {}

    def put_bf16(name, arr):
        raw, wide = to_bf16(arr)
        t[name] = ("BF16", arr.shape, raw.tobytes())
        ref[name] = wide.astype(np.float64)

    def put_f32(name, arr):
        a = np.asarray(arr, dtype=np.float32)
        t[name] = ("F32", a.shape, a.tobytes())
        ref[name] = a.astype(np.float64)

    def rand(*shape, scale=0.15):
        return rng.standard_normal(shape) * scale * cfg.wscale

    put_bf16(prefix + "embed_tokens.weight", rand(vocab, cfg.hidden, scale=0.5))
    put_bf16(prefix + "norm.weight", rand(cfg.hidden, scale=0.2))
    if not tied:
        put_bf16("lm_head.weight", rand(vocab, cfg.hidden, scale=0.3))
    key_dim = cfg.lkh * cfg.lkd
    value_dim = cfg.lvh * cfg.lvd
    conv_dim = key_dim * 2 + value_dim
    for i in range(cfg.layers):
        b = prefix + "layers.%d." % i
        put_bf16(b + "input_layernorm.weight", rand(cfg.hidden, scale=0.2))
        put_bf16(b + "post_attention_layernorm.weight", rand(cfg.hidden, scale=0.2))
        put_bf16(b + "mlp.gate_proj.weight", rand(cfg.inter, cfg.hidden))
        put_bf16(b + "mlp.up_proj.weight", rand(cfg.inter, cfg.hidden))
        put_bf16(b + "mlp.down_proj.weight", rand(cfg.hidden, cfg.inter))
        if cfg.types[i] == "full_attention":
            put_bf16(b + "self_attn.q_proj.weight", rand(cfg.heads * cfg.hd * 2, cfg.hidden))
            put_bf16(b + "self_attn.k_proj.weight", rand(cfg.kv * cfg.hd, cfg.hidden))
            put_bf16(b + "self_attn.v_proj.weight", rand(cfg.kv * cfg.hd, cfg.hidden))
            put_bf16(b + "self_attn.o_proj.weight", rand(cfg.hidden, cfg.heads * cfg.hd))
            put_bf16(b + "self_attn.q_norm.weight", rand(cfg.hd, scale=0.2))
            put_bf16(b + "self_attn.k_norm.weight", rand(cfg.hd, scale=0.2))
        else:
            put_bf16(b + "linear_attn.in_proj_qkv.weight", rand(conv_dim, cfg.hidden))
            put_bf16(b + "linear_attn.in_proj_z.weight", rand(value_dim, cfg.hidden))
            put_bf16(b + "linear_attn.in_proj_b.weight", rand(cfg.lvh, cfg.hidden))
            put_bf16(b + "linear_attn.in_proj_a.weight", rand(cfg.lvh, cfg.hidden))
            put_bf16(b + "linear_attn.out_proj.weight", rand(cfg.hidden, value_dim))
            put_bf16(b + "linear_attn.conv1d.weight", rand(conv_dim, 1, cfg.K, scale=0.4))
            put_f32(b + "linear_attn.dt_bias", rand(cfg.lvh, scale=0.5))
            put_f32(b + "linear_attn.A_log", np.log(rng.uniform(1.0, 8.0, cfg.lvh)))
            put_bf16(b + "linear_attn.norm.weight", 1.0 + rand(cfg.lvd, scale=0.1))
    return t, ref


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rms0(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1.0 + w)


def l2n(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


def linear_layer(x, W, b, cfg):
    T = x.shape[0]
    key_dim = cfg.lkh * cfg.lkd
    value_dim = cfg.lvh * cfg.lvd
    conv_dim = key_dim * 2 + value_dim
    qkv = x @ W[b + "linear_attn.in_proj_qkv.weight"].T
    z = x @ W[b + "linear_attn.in_proj_z.weight"].T
    bb = x @ W[b + "linear_attn.in_proj_b.weight"].T
    aa = x @ W[b + "linear_attn.in_proj_a.weight"].T
    cw = W[b + "linear_attn.conv1d.weight"][:, 0, :]
    pad = np.concatenate([np.zeros((cfg.K - 1, conv_dim)), qkv], 0)
    conv = np.zeros_like(qkv)
    for j in range(cfg.K):
        conv += pad[j : j + T] * cw[:, j][None, :]
    conv = silu(conv)
    q = conv[:, :key_dim].reshape(T, cfg.lkh, cfg.lkd)
    k = conv[:, key_dim : 2 * key_dim].reshape(T, cfg.lkh, cfg.lkd)
    v = conv[:, 2 * key_dim :].reshape(T, cfg.lvh, cfg.lvd)
    rep = cfg.lvh // cfg.lkh
    q = np.repeat(q, rep, axis=1)
    k = np.repeat(k, rep, axis=1)
    q = l2n(q) / np.sqrt(cfg.lkd)
    k = l2n(k)
    beta = sigmoid(bb)
    g = -np.exp(W[b + "linear_attn.A_log"]) * softplus(aa + W[b + "linear_attn.dt_bias"])
    S = np.zeros((cfg.lvh, cfg.lkd, cfg.lvd))
    out = np.zeros((T, cfg.lvh, cfg.lvd))
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        kv_mem = np.einsum("hkv,hk->hv", S, k[t])
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S += np.einsum("hk,hv->hkv", k[t], delta)
        out[t] = np.einsum("hkv,hk->hv", S, q[t])
    var = (out * out).mean(-1, keepdims=True)
    o = out / np.sqrt(var + cfg.eps) * W[b + "linear_attn.norm.weight"] * silu(z.reshape(T, cfg.lvh, cfg.lvd))
    return o.reshape(T, value_dim) @ W[b + "linear_attn.out_proj.weight"].T


def full_layer(x, W, b, cfg):
    T = x.shape[0]
    hd = cfg.hd
    rd = cfg.rd
    qg = (x @ W[b + "self_attn.q_proj.weight"].T).reshape(T, cfg.heads, 2 * hd)
    q = qg[..., :hd]
    gate = qg[..., hd:]
    k = (x @ W[b + "self_attn.k_proj.weight"].T).reshape(T, cfg.kv, hd)
    v = (x @ W[b + "self_attn.v_proj.weight"].T).reshape(T, cfg.kv, hd)
    q = rms0(q, W[b + "self_attn.q_norm.weight"], cfg.eps)
    k = rms0(k, W[b + "self_attn.k_norm.weight"], cfg.eps)
    inv = 1.0 / (cfg.theta ** (np.arange(0, rd, 2) / rd))
    ang = np.arange(T)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]

    def rot(a):
        ar, ap = a[..., :rd], a[..., rd:]
        h = rd // 2
        rotated = np.concatenate([-ar[..., h:], ar[..., :h]], -1)
        return np.concatenate([ar * cos + rotated * sin, ap], -1)

    q = rot(q)
    k = rot(k)
    group = cfg.heads // cfg.kv
    kk = np.repeat(k, group, axis=1)
    vv = np.repeat(v, group, axis=1)
    scores = np.einsum("thd,shd->hts", q, kk) / np.sqrt(hd)
    mask = np.triu(np.ones((T, T), dtype=bool), 1)
    scores = np.where(mask[None], -np.inf, scores)
    scores = scores - scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p = p / p.sum(-1, keepdims=True)
    out = np.einsum("hts,shd->thd", p, vv) * sigmoid(gate)
    return out.reshape(T, cfg.heads * hd) @ W[b + "self_attn.o_proj.weight"].T


def forward(ids, W, cfg, prefix, tied):
    x = W[prefix + "embed_tokens.weight"][ids]
    for i in range(cfg.layers):
        b = prefix + "layers.%d." % i
        h = rms0(x, W[b + "input_layernorm.weight"], cfg.eps)
        if cfg.types[i] == "full_attention":
            x = x + full_layer(h, W, b, cfg)
        else:
            x = x + linear_layer(h, W, b, cfg)
        h = rms0(x, W[b + "post_attention_layernorm.weight"], cfg.eps)
        m = silu(h @ W[b + "mlp.gate_proj.weight"].T) * (h @ W[b + "mlp.up_proj.weight"].T)
        x = x + m @ W[b + "mlp.down_proj.weight"].T
    x = rms0(x, W[prefix + "norm.weight"], cfg.eps)
    head = W[prefix + "embed_tokens.weight"] if tied else W["lm_head.weight"]
    return x @ head.T


def config_json(cfg, vocab, tied, nested):
    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": cfg.hidden,
        "intermediate_size": cfg.inter,
        "num_hidden_layers": cfg.layers,
        "num_attention_heads": cfg.heads,
        "num_key_value_heads": cfg.kv,
        "head_dim": cfg.hd,
        "vocab_size": vocab,
        "rms_norm_eps": cfg.eps,
        "linear_num_key_heads": cfg.lkh,
        "linear_num_value_heads": cfg.lvh,
        "linear_key_head_dim": cfg.lkd,
        "linear_value_head_dim": cfg.lvd,
        "linear_conv_kernel_dim": cfg.K,
        "layer_types": cfg.types,
        "rope_parameters": {"rope_theta": cfg.theta, "partial_rotary_factor": cfg.partial},
        "hidden_act": "silu",
        "tie_word_embeddings": tied,
    }
    if nested:
        return {"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": text, "tie_word_embeddings": tied}
    return text



def round_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def fake_quant(w, bits):
    rows, cols = w.shape
    g = w.astype(np.float32).reshape(rows, cols // 32, 32)
    if bits == 8:
        amax = np.abs(g).max(-1, keepdims=True)
        s = (amax / np.float32(127.0)).astype(np.float16).astype(np.float32)
        safe = np.where(s > 0, s, np.float32(1.0))
        q = np.where(s > 0, round_away(g / safe), 0.0)
        q = np.clip(q, -127, 127).astype(np.float32)
        out = q * s
    else:
        lo = g.min(-1, keepdims=True)
        hi = g.max(-1, keepdims=True)
        mn = lo.astype(np.float16).astype(np.float32)
        s = ((hi - mn) / np.float32(15.0)).astype(np.float16).astype(np.float32)
        safe = np.where(s > 0, s, np.float32(1.0))
        q = np.where(s > 0, round_away((g - mn) / safe), 0.0)
        q = np.clip(q, 0, 15).astype(np.float32)
        out = q * s + mn
    return out.reshape(rows, cols).astype(np.float64)


def quantized_weights(W, cfg, prefix, tied, bits):
    Wq = dict(W)
    Wq[prefix + "embed_tokens.weight"] = fake_quant(W[prefix + "embed_tokens.weight"], 8)
    if not tied:
        Wq["lm_head.weight"] = fake_quant(W["lm_head.weight"], 8)
    for i in range(cfg.layers):
        b = prefix + "layers.%d." % i
        names = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
        if cfg.types[i] == "full_attention":
            names += ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"]
        else:
            names += ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight"]
        for n in names:
            Wq[b + n] = fake_quant(W[b + n], bits)
    return Wq


def greedy(ids, W, cfg, prefix, tied, tok, count, stops):
    out = []
    cur = list(ids)
    for _ in range(count):
        lg = forward(np.array(cur), W, cfg, prefix, tied)[-1]
        nxt = int(np.argmax(lg[: tok.get_vocab_size()]))
        if nxt in stops:
            break
        out.append(nxt)
        cur.append(nxt)
    return out


ENCODE_TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces and    multiple   gaps",
    "line one\nline two\r\n\r\nline four",
    "It's what they've done; we'll see, I'd say.",
    "Numbers 12345 and 3.14159 and 2026-11-14",
    "Caf\u00e9 cr\u00e8me na\u00efve \u00fcber",
    "\u4f60\u597d\uff0c\u4e16\u754c\u3002",
    "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c",
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
    "emoji \U0001f600 and \u2192 arrows",
    "def f(x):\n    return x*2  # double\n",
    "<|im_start|>user\nhi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nhello",
    "tabs\tand\u00a0nbsp and \u2003 em space",
    "trailing spaces   ",
    "\n\n\n",
    "'s 'S 'RE 'll x'd",
    "a\u0301bc combining",
    "",
]
LOGIT_TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog. It's a fine day.",
    "def add(a, b):\n    return a + b\n",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
]
GEN_TEXT = "The quick brown fox"
GEN_COUNT = 10


class MidCfg(Cfg):
    hidden = 2560
    inter = 9216
    layers = 2
    heads = 16
    kv = 4
    hd = 256
    lkh = 16
    lvh = 32
    lkd = 128
    lvd = 128
    K = 4
    theta = 10000000.0
    partial = 0.25
    types = ["linear_attention", "full_attention"]


class WideCfg(Cfg):
    hidden = 128
    inter = 256
    layers = 2
    heads = 4
    kv = 2
    hd = 64
    lkh = 2
    lvh = 4
    lkd = 128
    lvd = 128
    K = 4
    partial = 0.25
    types = ["linear_attention", "full_attention"]


def build(outdir, seed, prefix, tied, nested, cfg=None, rows=None, quant=True):
    os.makedirs(outdir, exist_ok=True)
    cfg = cfg or Cfg()
    tok = build_tokenizer(os.path.join(outdir, "tokenizer.json"))
    vocab = rows or tok.get_vocab_size()
    rng = np.random.default_rng(seed)
    tensors, W = make_weights(cfg, vocab, rng, prefix, tied)
    write_safetensors(os.path.join(outdir, "model.safetensors"), tensors)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config_json(cfg, vocab, tied, nested), f, indent=1)

    expected = {"encode": [], "logits": [], "generate": None, "vocab": tok.get_vocab_size()}
    for text in ENCODE_TEXTS:
        expected["encode"].append({"text": text, "ids": tok.encode(text).ids})
    for text in LOGIT_TEXTS:
        ids = tok.encode(text).ids
        lg = forward(np.array(ids), W, cfg, prefix, tied)[-1]
        expected["logits"].append({"text": text, "ids": ids, "last": lg.tolist()})
    ids = tok.encode(GEN_TEXT).ids
    stops = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
    out = []
    cur = list(ids)
    for _ in range(GEN_COUNT):
        lg = forward(np.array(cur), W, cfg, prefix, tied)[-1]
        nxt = int(np.argmax(lg[: tok.get_vocab_size()]))
        if nxt in stops:
            break
        out.append(nxt)
        cur.append(nxt)
    expected["generate"] = {"text": GEN_TEXT, "count": GEN_COUNT, "ids": out, "decoded": tok.decode(out, skip_special_tokens=False)}
    expected["quant"] = {}
    for bits in (8, 4) if quant else ():
        Wq = quantized_weights(W, cfg, prefix, tied, bits)
        entry = {"logits": [], "generate": None}
        for text in LOGIT_TEXTS:
            ids_q = tok.encode(text).ids
            entry["logits"].append({"text": text, "ids": ids_q, "last": forward(np.array(ids_q), Wq, cfg, prefix, tied)[-1].tolist()})
        gen_q = greedy(tok.encode(GEN_TEXT).ids, Wq, cfg, prefix, tied, tok, GEN_COUNT, stops)
        entry["generate"] = {"text": GEN_TEXT, "count": GEN_COUNT, "ids": gen_q, "decoded": tok.decode(gen_q, skip_special_tokens=False)}
        expected["quant"][str(bits)] = entry
    with open(os.path.join(outdir, "expected.json"), "w") as f:
        json.dump(expected, f)
    cases = {"encode": ENCODE_TEXTS, "logits": LOGIT_TEXTS, "generate": {"text": GEN_TEXT, "count": GEN_COUNT}}
    with open(os.path.join(outdir, "cases.json"), "w") as f:
        json.dump(cases, f)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny")
    if len(sys.argv) > 2 and sys.argv[2] == "wide":
        build(os.path.join(root, "wide"), 9, "model.", False, False, WideCfg())
    elif len(sys.argv) > 2 and sys.argv[2] == "mid":
        build(os.path.join(root, "mid"), 5, "model.language_model.", False, True, MidCfg(), 5000, quant=False)
    else:
        build(os.path.join(root, "plain"), 11, "model.", False, False)
        build(os.path.join(root, "nested"), 23, "model.language_model.", True, True)
