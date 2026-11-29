# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Места пазов контактов батарейки по фото донора (вид со стороны кнопок).

    uv run hardware/keychain_board/photo_slots.py hardware/keychain_board/donor_top_photo.jpg [картинка.png]

В STEP пазов нет — контакты там лежат на нижней грани. На фото у донора видны пайки «+» и «−» на верхней стороне.
Перспективу снимаем гомографией по 7 точкам контура, координаты которых известны из STEP (центры вырезов под стойки
и углы выреза в крае +y). Точки на фото отмечены вручную по увеличенным кадрам (пиксели исходного снимка 452 × 343).
Печатает невязку по опорным точкам и места паек в координатах от центра платы (см. README.md).
С вторым аргументом рисует на фото пазы v15 (красный), v16 (голубой) и контакты из STEP (жёлтый).
"""

import math
import sys

import numpy as np

# пиксель фото -> точка от центра платы, мм (STEP: вырезы под стойки и угол выреза в крае +y)
REF = [
    ((9.6, 96.2), (-15.825, 9.975)),
    ((60.0, 326.7), (-15.825, -9.975)),
    ((383.0, 56.7), (16.775, 6.925)),
    ((416.0, 204.6), (16.775, -6.925)),
    ((152.0, 53.0), (-3.275, 11.25)),
    ((221.0, 39.0), (3.025, 11.25)),
    ((227.0, 64.0), (3.025, 8.85)),
]
# пайки на фото: «+» — середины коротких сторон площадки и её угол по ширине; «−» — края пятна припоя
PLUS = {"верх": (158.75, 97.0), "низ": (149.2, 131.5), "угол1": (150.0, 94.0), "угол2": (167.5, 100.0)}
MINUS = {"верх": (365.0, 121.0), "низ": (372.0, 151.0), "лево": (363.0, 135.0), "право": (382.0, 135.0)}
EASYEDA = (-1.62, 0.45)  # центр платы в координатах EasyEDA, мм


def homography(pairs):
    a = []
    for (u, v), (x, y) in pairs:
        a.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        a.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    return np.linalg.svd(np.array(a))[2][-1].reshape(3, 3)


H = homography(REF)


def to_board(p):
    q = H @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def main() -> None:
    for (u, v), xy in REF:
        r = to_board((u, v))
        print(f"опора {xy} -> ({r[0]:.2f}; {r[1]:.2f}), невязка {math.dist(r, xy):.2f} мм")
    a, b = to_board(PLUS["верх"]), to_board(PLUS["низ"])
    c = (a + b) / 2
    ang = math.degrees(math.atan2(*(a - b)[::-1]))
    width = math.dist(to_board(PLUS["угол1"]), to_board(PLUS["угол2"]))
    print(f"«+»: центр ({c[0]:.2f}; {c[1]:.2f}), ось {ang:.1f}° к оси x, пайка {math.dist(a, b):.2f} × {width:.2f} мм")
    m = {k: to_board(p) for k, p in MINUS.items()}
    print(f"«−»: x {m['лево'][0]:.2f}…{m['право'][0]:.2f}, y {m['низ'][1]:.2f}…{m['верх'][1]:.2f}")
    if len(sys.argv) > 2:
        draw(sys.argv[2])


def draw(out: str) -> None:
    from PIL import Image, ImageDraw

    k = 3
    im = Image.open(sys.argv[1]).convert("RGB")
    im = im.resize((im.width * k, im.height * k), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    hi = np.linalg.inv(H)

    def px(x, y):
        q = hi @ np.array([x, y, 1.0])
        return (k * q[0] / q[2], k * q[1] / q[2])

    def oval(cx, cy, w, h, rot, n=40):
        a = math.radians(rot)
        u = (math.cos(a + math.pi / 2), math.sin(a + math.pi / 2))
        v = (math.cos(a), math.sin(a))
        half, r, pts = (h - w) / 2, w / 2, []
        for s in (1, -1):
            for i in range(n + 1):
                t = math.pi * i / n + (0 if s == 1 else math.pi)
                pts.append((cx + s * u[0] * half + r * (math.cos(t) * v[0] + math.sin(t) * u[0]),
                            cy + s * u[1] * half + r * (math.cos(t) * v[1] + math.sin(t) * u[1])))
        return pts

    def line(pts, col, w):
        q = [px(*p) for p in pts]
        d.line(q + [q[0]], fill=col, width=w)

    def ours(x, y):  # EasyEDA -> от центра платы
        return x - EASYEDA[0], y - EASYEDA[1]

    line(oval(*ours(-5.499, 4.900), 0.8, 2.6, 336), (255, 60, 60), 4)
    line(oval(*ours(11.755, 0.200), 0.8, 2.6, 0), (255, 60, 60), 4)
    line(oval(*ours(-5.85, 6.37), 0.8, 2.6, 330), (60, 220, 255), 4)
    line(oval(*ours(-5.85, 6.37), 1.6, 3.4, 330), (60, 220, 255), 2)
    line(oval(*ours(12.55, 0.20), 0.8, 2.6, 0), (60, 220, 255), 4)
    line([(-4.54, 4.10), (-2.375, 2.85), (-0.375, 6.314), (-2.54, 7.564)], (255, 220, 0), 2)
    line([(12.625, -2.25), (14.125, -2.25), (14.125, 1.75), (12.625, 1.75)], (255, 220, 0), 2)
    im.save(out)


if __name__ == "__main__":
    main()
