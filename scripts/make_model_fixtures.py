import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

csyc = sys.argv[1] if len(sys.argv) > 1 else "./csyc"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "tests/fixtures/model")
out.mkdir(parents=True, exist_ok=True)

program = """#inc basic as bc;
#inc ai as ai;
m = ai::model(2, 4);
ai::sequential(m, [{"layer": "dense", "units": 5, "act": "relu"}, {"layer": "dense", "units": 3}], 11);
ai::model_save(m, "%s", {"meta": {"labels": ["a", "b", "c"], "input": {"size": [2, 2]}}});
""" % str(out / "mlp.safetensors")
with tempfile.NamedTemporaryFile("w", suffix=".csy", delete=False) as f:
    f.write(program)
subprocess.run([csyc, f.name], check=True, capture_output=True)


def read(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    return json.loads(data[8:8 + n]), data[8 + n:]


def write(path, header, body):
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(text)) + text + body)


header, body = read(out / "mlp.safetensors")

h = json.loads(json.dumps(header))
h["__metadata__"]["version"] = "2"
write(out / "bad_version.safetensors", h, body)

h = json.loads(json.dumps(header))
h["__metadata__"]["format"] = "other"
write(out / "bad_format.safetensors", h, body)

h = json.loads(json.dumps(header))
spec = json.loads(h["__metadata__"]["spec"])
spec["width"] = 0
h["__metadata__"]["spec"] = json.dumps(spec, separators=(",", ":"))
write(out / "bad_spec.safetensors", h, body)

h = json.loads(json.dumps(header))
spec = json.loads(h["__metadata__"]["spec"])
spec["layers"][1]["in"] = 6
h["__metadata__"]["spec"] = json.dumps(spec, separators=(",", ":"))
write(out / "bad_chain.safetensors", h, body)

h = json.loads(json.dumps(header))
name = "layers.0.dense.weight"
h[name]["shape"] = [5, 4]
write(out / "bad_shape.safetensors", h, body)

h = json.loads(json.dumps(header))
del h["layers.1.dense.bias"]
write(out / "missing_tensor.safetensors", h, body)

raw = (out / "mlp.safetensors").read_bytes()
(out / "truncated.safetensors").write_bytes(raw[: len(raw) - 30])

rng = np.random.default_rng(5)
w1 = rng.uniform(-1, 1, (3, 4)).astype("<f4")
b1 = rng.uniform(-0.5, 0.5, 3).astype("<f4")
w2 = rng.uniform(-1, 1, (2, 3)).astype("<f4")
b2 = rng.uniform(-0.5, 0.5, 2).astype("<f4")
tensors = [("fc1.weight", w1), ("fc1.bias", b1), ("fc2.weight", w2), ("fc2.bias", b2)]
header = {"__metadata__": {"format": "pt"}}
offset = 0
chunks = []
for name, t in tensors:
    raw = t.tobytes()
    header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
    offset += len(raw)
    chunks.append(raw)
write(out / "foreign.safetensors", header, b"".join(chunks))
x = np.array([[0.5, -1.0, 0.25, 2.0]], dtype=np.float64)
hidden = np.maximum(0, x @ w1.astype(np.float64).T + b1)
print((hidden @ w2.astype(np.float64).T + b2).tolist())
