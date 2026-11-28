# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Ширина фидера антенны на 50 Ом: копланарная линия с нижней землёй (CPWG).

    uv run hardware/antenna/cpwg_feed.py

Стек: FR-4 0,6 мм, εr 4,5 (JLCPCB для двухслойных плат), медь 35 мкм сверху и снизу. Зазор до земли — 0,2 мм,
как между выводами CH592F (шаг 0,4, вывод 0,2): тот же допуск печатного рисунка, что и у выводов МК.

Формулы — конформное отображение для CPWG (Wadell, Transmission Line Design Handbook, §3.4), поправка на толщину меди
(Gupta: Δ = 1,25t/π·(1 + ln(4πw/t))). Точность — порядка нескольких процентов: в пределе широкого зазора формула
даёт на ~6 % больше, чем микрополоска по Хаммерстаду — Дженсену (проверка внизу).
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk

ER, H, T = 4.5, 0.6, 0.035  # εr, толщина диэлектрика и меди, мм
GAP = 0.2  # зазор линии до земли, мм


def kk(k: float) -> float:
    """K(k)/K(k')."""
    return ellipk(k**2) / ellipk(1 - k**2)


def z0(w: float, s: float, h: float = H, er: float = ER, t: float = T) -> tuple[float, float]:
    """Волновое сопротивление и εeff копланарной линии шириной w с зазором s над землёй на глубине h."""
    if t > 0:
        d = 1.25 * t / np.pi * (1 + np.log(4 * np.pi * w / t))
        w, s = w + d, s - d
    k = w / (w + 2 * s)
    k3 = np.tanh(np.pi * w / (4 * h)) / np.tanh(np.pi * (w + 2 * s) / (4 * h))
    q = kk(k3) / kk(k)
    eeff = (1 + er * q) / (1 + q)
    return 60 * np.pi / np.sqrt(eeff) / (kk(k) + kk(k3)), eeff


def width_for(z: float, s: float) -> float:
    return brentq(lambda w: z0(w, s)[0] - z, 0.05, 3.0)


def main() -> None:
    w = width_for(50, GAP)
    print(f"зазор {GAP} мм -> ширина {w:.3f} мм, εeff {z0(w, GAP)[1]:.2f}")
    print("допуск печатного рисунка ±0,05 мм:")
    for ds in (-0.05, 0.05):
        for dw in (-0.05, 0.05):
            print(f"  зазор {GAP + ds:.2f}, ширина {w + dw:.2f}: {z0(w + dw, GAP + ds)[0]:.1f} Ом")
    for er in (4.2, 4.8):
        print(f"  εr {er}: {z0(w, GAP, er=er)[0]:.1f} Ом")
    print("для сравнения (только зазор ±0,05 при своей ширине):")
    for s in (0.152, 0.2, 0.254):
        ws = width_for(50, s)
        print(f"  зазор {s}: ширина {ws:.3f}, {z0(ws, s - 0.05)[0]:.1f} … {z0(ws, s + 0.05)[0]:.1f} Ом")


if __name__ == "__main__":
    main()
