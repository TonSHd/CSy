import struct
import sys
import wave
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/media")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

h, w = 20, 24
y, x = np.mgrid[0:h, 0:w]
rgb = np.stack([(x * 10) % 256, (y * 12) % 256, ((x + y) * 5) % 256], -1).astype(int)
rgb = np.clip(rgb + rng.integers(-6, 7, rgb.shape), 0, 255).astype(np.uint8)
gray = rgb[:, :, 0]
alpha = ((x * 10) % 256).astype(np.uint8)


def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def adam7_png(pixels):
    height, width, channels = pixels.shape
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    raw = bytearray()
    for x0, y0, dx, dy in passes:
        sub = pixels[y0::dy, x0::dx]
        for row in sub:
            raw.append(0)
            raw += row.tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


Image.fromarray(rgb).save(out / "rgb.png")
Image.fromarray(rgb).save(out / "rgb.bmp")
Image.fromarray(rgb).save(out / "rgb.ppm")
Image.fromarray(gray).save(out / "gray.png")
Image.fromarray(gray).save(out / "gray.pgm")
Image.fromarray(np.dstack([rgb, alpha])).save(out / "rgba.png")
Image.fromarray(gray.astype(np.uint16) * 257).save(out / "gray16.png")
Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=16).save(out / "pal.png")
Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=16).save(out / "pal.gif")
(out / "adam7.png").write_bytes(adam7_png(rgb))
Image.fromarray(rgb).save(out / "rgb444.jpg", quality=90, subsampling=0)
Image.fromarray(rgb).save(out / "rgb420.jpg", quality=90, subsampling=2)
Image.fromarray(gray).save(out / "gray.jpg", quality=90)
Image.fromarray(rgb).save(out / "rgb444.jpg.progressive", quality=90, subsampling=0, progressive=True, format="JPEG")

rate = 8000
t = np.arange(int(rate * 0.25)) / rate
sig = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 1500 * t) * np.exp(-t * 6)
stereo = np.stack([sig, 0.5 * sig], 1)
with wave.open(str(out / "tone16.wav"), "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(rate)
    f.writeframes((stereo * 32767).astype("<i2").tobytes())
data = sig.astype("<f4").tobytes()
header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32) + b"data" + struct.pack("<I", len(data))
(out / "tone32f.wav").write_bytes(header + data)


def y4m(name, chroma, tag, frames, full):
    fh, fw = 12, 16
    chunks = []
    for i in range(frames):
        yy = (np.arange(fw)[None, :] * 9 + np.arange(fh)[:, None] * 5 + i * 20) % 220 + 16
        yy = yy.astype(np.uint8)
        if chroma == "mono":
            planes = [yy]
        elif chroma == "444":
            planes = [yy, np.full((fh, fw), 100 + i * 10, np.uint8), np.full((fh, fw), 150 - i * 10, np.uint8)]
        else:
            planes = [yy, np.full((fh // 2, fw // 2), 100 + i * 10, np.uint8), np.full((fh // 2, fw // 2), 150 - i * 10, np.uint8)]
        chunks.append(b"FRAME\n" + b"".join(p.tobytes() for p in planes))
    head = f"YUV4MPEG2 W{fw} H{fh} F25:1 Ip A1:1 C{tag}" + (" XCOLORRANGE=FULL" if full else "") + "\n"
    (out / name).write_bytes(head.encode() + b"".join(chunks))


y4m("clip444.y4m", "444", "444", 4, False)
y4m("clip420.y4m", "420", "420mpeg2", 4, False)
y4m("clipmono.y4m", "mono", "mono", 3, True)

frames = []
for i in range(5):
    a = np.zeros((12, 16, 3), np.uint8)
    a[:, :, 0] = i * 40
    a[i * 2:i * 2 + 4, 3:9, 1] = 200
    a[:, :, 2] = np.arange(16) * 8
    frames.append(Image.fromarray(a).convert("P", palette=Image.ADAPTIVE, colors=32))
frames[0].save(out / "anim.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)

png = (out / "rgb.png").read_bytes()
corrupt = bytearray(png)
corrupt[40] ^= 0xFF
(out / "bad_crc.png").write_bytes(bytes(corrupt))
(out / "bad_trunc.png").write_bytes(png[: len(png) // 2])
wav = bytearray((out / "tone16.wav").read_bytes())
wav[20] = 2
(out / "bad_format.wav").write_bytes(bytes(wav))
bmp = bytearray((out / "rgb.bmp").read_bytes())
bmp[30] = 1
(out / "bad_rle.bmp").write_bytes(bytes(bmp))
clip = (out / "clip444.y4m").read_bytes()
(out / "bad_trunc.y4m").write_bytes(clip[:-40])
(out / "not_media.txt").write_bytes(b"this is not an image\n")
Image.fromarray(rgb[:10, :12]).save(out / "small.png")
