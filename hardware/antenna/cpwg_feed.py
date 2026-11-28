# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Фидер антенны на 50 Ом: копланарная линия с нижней землёй (CPWG), полевой расчёт поперечного сечения.

    uv run hardware/antenna/cpwg_feed.py            # шаг сетки 2,5 мкм, ~10 с (Z0 завышено на ~0,5 Ом)
    uv run hardware/antenna/cpwg_feed.py --fine     # шаг 1,25 мкм, ~1 мин — эти числа в README

Стек JLCPCB для платы 0,6 мм, 2 слоя, 1 oz — JLC0206 (их калькулятор импеданса, 29.11.2026): ядро FR-4 0,5 мм
без меди, εr 4,5, медь 0,03 мм сверху и снизу. Зазор до земли — 0,2 мм, как между выводами CH592F (шаг 0,4, вывод 0,2).

Решатель — квазистатический, метод конечных объёмов на неравномерной сетке: потенциал в поперечном сечении,
погонная ёмкость с диэлектриком C и в воздухе C0, Z0 = 1 / (c·√(C·C0)). Половина сечения (симметрия),
внешний короб — земля. Паяльная маска не моделируется — для неё берём калькулятор JLCPCB.

Проверки (29.11.2026): микрополоска 1,1 мм на 0,6 мм — 50,88 Ом против 50,82 по Хаммерстаду — Дженсену;
CPWG с тонкой медью — 60,3 Ом против 60,0 по формуле конформного отображения (Wadell); на стеке JLC0206 без маски
ширина на 50 Ом — 0,635 мм против 0,6335 мм у калькулятора JLCPCB.
"""

import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.optimize import brentq

C_LIGHT = 299792458.0
EPS0 = 8.854187817e-12
ER, H, T, GAP = 4.5, 0.5, 0.03, 0.2  # εr, ядро, медь, зазор — мм
JLC = {"без маски": 0.6335, "с маской": 0.5766}  # ширина на 50 Ом при зазоре 0,2, калькулятор JLCPCB, 29.11.2026


def axis(breaks: list[float], fine: float, coarse: float, length: float) -> np.ndarray:
    """Узлы сетки: шаг fine в ±0,15 мм от границ проводников, дальше растёт до coarse."""
    pts = {0.0, length}
    for b in breaks:
        for k in np.arange(-0.15, 0.1501, fine):
            if 0 <= b + k <= length:
                pts.add(round(b + k, 6))
    xs = sorted(pts)
    out = [xs[0]]
    for v in xs[1:]:
        while v - out[-1] > coarse * 1.0001:
            prev = out[-1] - out[-2] if len(out) > 1 else fine
            out.append(out[-1] + min(coarse, max(fine, prev * 1.3)))
        if v - out[-1] > 1e-7:
            out.append(v)
    return np.array(out)


def z0(w: float, s: float = GAP, h: float = H, t: float = T, er: float = ER, ground: float = 3.0, fine: float = 0.0025) -> float:
    """Волновое сопротивление CPWG: полоска w, зазор s, боковые земли шириной ground, нижняя земля на глубине h."""
    x = axis([w / 2, w / 2 + s, w / 2 + s + ground], fine, 0.1, w / 2 + s + ground + 4 * h + 3)
    y = axis([0.0, h, h + t], fine, 0.1, h + 5)
    xc, yc = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    dx, dy = np.diff(x), np.diff(y)
    nx, ny = len(xc), len(yc)
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    in_cu = (yy >= h) & (yy <= h + t)
    sig = in_cu & (xx <= w / 2)
    gnd = in_cu & (xx >= w / 2 + s) & (xx <= w / 2 + s + ground)
    fixed = sig | gnd
    val = np.where(sig, 1.0, 0.0)

    def capacitance(eps_r: float) -> float:
        e = np.where(yy < h, eps_r, 1.0)
        free = ~fixed
        idx = -np.ones((nx, ny), int)
        idx[free] = np.arange(free.sum())
        rows, cols, data = [], [], []
        b = np.zeros(free.sum())
        for i in range(nx):
            for j in range(ny):
                if not free[i, j]:
                    continue
                p, diag = idx[i, j], 0.0
                for ii, jj, area in ((i - 1, j, dy[j]), (i + 1, j, dy[j]), (i, j - 1, dx[i]), (i, j + 1, dx[i])):
                    if ii < 0:
                        continue  # x = 0 — симметрия
                    if ii >= nx or jj < 0 or jj >= ny:
                        diag += e[i, j] * area / ((dx[i] if ii >= nx else dy[j]) / 2)  # короб и нижняя земля
                        continue
                    dist = abs(xc[ii] - xc[i]) if ii != i else abs(yc[jj] - yc[j])
                    g = 2 * e[i, j] * e[ii, jj] / (e[i, j] + e[ii, jj]) * area / dist
                    diag += g
                    if free[ii, jj]:
                        rows.append(p)
                        cols.append(idx[ii, jj])
                        data.append(-g)
                    else:
                        b[p] += g * val[ii, jj]
                rows.append(p)
                cols.append(p)
                data.append(diag)
        a = sp.csc_matrix((data, (rows, cols)), shape=(free.sum(), free.sum()))
        phi = val.copy()
        phi[free] = spl.spsolve(a, b)
        ex = 2 * e[:-1] * e[1:] / (e[:-1] + e[1:])
        ey = 2 * e[:, :-1] * e[:, 1:] / (e[:, :-1] + e[:, 1:])
        dxc, dyc = np.diff(xc)[:, None], np.diff(yc)[None, :]
        energy = np.sum(ex * (np.diff(phi, axis=0) / dxc) ** 2 * dxc * dy[None, :])
        energy += np.sum(ey * (np.diff(phi, axis=1) / dyc) ** 2 * dx[:, None] * dyc)
        energy += np.sum(e[-1] * phi[-1] ** 2 / (dx[-1] / 2) * dy)
        energy += np.sum(e[:, 0] * phi[:, 0] ** 2 / (dy[0] / 2) * dx)
        energy += np.sum(e[:, -1] * phi[:, -1] ** 2 / (dy[-1] / 2) * dx)
        return 2 * energy * EPS0  # обе половины сечения, V = 1

    return 1 / (C_LIGHT * np.sqrt(capacitance(er) * capacitance(1.0)))


def main() -> None:
    fine = 0.00125 if "--fine" in sys.argv else 0.0025
    w50 = brentq(lambda w: z0(w, fine=fine) - 50, 0.4, 0.9, xtol=2e-3)
    print(f"стек JLC0206, зазор {GAP} мм, без маски: ширина на 50 Ом {w50:.3f} мм (JLCPCB: {JLC['без маски']})")
    print(f"с маской — по калькулятору JLCPCB: {JLC['с маской']} мм; на плате — 0,58 мм")
    w = 0.58
    print(f"ширина {w} без маски: {z0(w, fine=fine):.1f} Ом (маска снижает — по JLCPCB до 50)")
    print("допуск печатного рисунка ±0,05 мм (без маски):")
    for dw, ds in ((-0.05, 0.05), (0.05, -0.05)):
        print(f"  ширина {w + dw:.2f}, зазор {GAP + ds:.2f}: {z0(w + dw, GAP + ds, fine=fine):.1f} Ом")


if __name__ == "__main__":
    main()
