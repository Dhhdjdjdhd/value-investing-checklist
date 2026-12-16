# -*- coding: utf-8 -*-
# 헤더 로고와 같은 디자인으로 app.ico 생성 (그라데이션 둥근 사각형 + 행성 링)
import os
from PIL import Image, ImageDraw

S = 1024  # 크게 그린 뒤 축소 (안티앨리어싱)
c1, c2 = (56, 189, 248), (139, 92, 246)

# 대각선 그라데이션
grad = Image.new("RGBA", (S, S))
px = grad.load()
for y in range(S):
    for x in range(S):
        t = (x + y) / (2 * (S - 1))
        px[x, y] = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3)) + (255,)

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * 0.25), fill=255)
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
img.paste(grad, (0, 0), mask)

# 행성 원
d = ImageDraw.Draw(img)
cx = cy = S / 2
r = S * 13 / 64
w = int(S * 3.5 / 64)
d.ellipse((cx - r, cy - r, cx + r, cy + r), outline="white", width=w)

# 기울어진 링 (별도 레이어에 그려 회전)
ring = Image.new("RGBA", (S, S), (0, 0, 0, 0))
rx, ry = S * 23 / 64, S * 8 / 64
ImageDraw.Draw(ring).ellipse((cx - rx, cy - ry, cx + rx, cy + ry),
                             outline=(255, 255, 255, 200), width=int(S * 2.5 / 64))
ring = ring.rotate(20, resample=Image.BICUBIC, center=(cx, cy))
img = Image.alpha_composite(img, ring)

# 위성 점
d = ImageDraw.Draw(img)
sx, sy, sr = S * 51 / 64, S * 24 / 64, S * 3 / 64
d.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill="white")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.ico")
img.resize((256, 256), Image.LANCZOS).save(
    out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.resize((256, 256), Image.LANCZOS).save(out.replace(".ico", "_preview.png"))
print(out)
