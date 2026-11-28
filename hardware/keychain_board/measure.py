# /// script
# requires-python = ">=3.11"
# dependencies = ["cadquery-ocp"]
# ///
"""Размеры платы брелка из STEP: контур, отверстия и посадочные места на верхней грани.

    uv run hardware/keychain_board/measure.py hardware/keychain_board/keychain_board.step

Печатает рёбра нижней грани платы (y = 0) и рамки посадочных мест на верхней (y = 0,6) в координатах модели (X, Z)
и в наших (x = −Z — к торцу без петли, y = −X — к краю с вырезом и антенной, вид со стороны кнопок).
"""

import sys

from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.Bnd import Bnd_Box
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line, GeomAbs_Plane
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def faces(shape):
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        yield TopoDS.Face(e.Current())
        e.Next()


def wires(face):
    e = TopExp_Explorer(face, TopAbs_WIRE)
    while e.More():
        yield TopoDS.Wire(e.Current())
        e.Next()


def ours(x: float, z: float) -> str:
    return f"({-z:7.3f}; {-x:7.3f})"


def plane_at(shape, y: float):
    """Самая большая горизонтальная грань на высоте y."""
    best = None
    for f in faces(shape):
        a = BRepAdaptor_Surface(f)
        if a.GetType() != GeomAbs_Plane or abs(a.Plane().Axis().Direction().Y()) < 0.99:
            continue
        if abs(a.Plane().Location().Y() - y) > 1e-6:
            continue
        b = Bnd_Box()
        BRepBndLib.Add_s(f, b)
        size = (b.CornerMax().X() - b.CornerMin().X()) * (b.CornerMax().Z() - b.CornerMin().Z())
        if best is None or size > best[0]:
            best = (size, f)
    return best[1]


def main(path: str) -> None:
    r = STEPControl_Reader()
    r.ReadFile(path)
    r.TransferRoots()
    shape = r.OneShape()

    print("Нижняя грань платы (y = 0): рёбра, наши координаты")
    for k, w in enumerate(wires(plane_at(shape, 0.0))):
        print(f"--- контур {k}")
        we = BRepTools_WireExplorer(w)
        while we.More():
            c = BRepAdaptor_Curve(we.Current())
            p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
            seg = f"{ours(p0.X(), p0.Z())} -> {ours(p1.X(), p1.Z())}"
            if c.GetType() == GeomAbs_Circle:
                ce = c.Circle().Location()
                print(f"дуга   {seg}  центр {ours(ce.X(), ce.Z())} R {c.Circle().Radius():.3f}")
            elif c.GetType() == GeomAbs_Line:
                print(f"прямая {seg}")
            else:
                print(f"кривая {seg}")
            we.Next()

    print("\nВерхняя грань платы (y = 0,6): рамки посадочных мест, наши координаты")
    for w in list(wires(plane_at(shape, 0.6)))[1:]:
        b = Bnd_Box()
        BRepBndLib.Add_s(w, b)
        x0, z0, x1, z1 = b.CornerMin().X(), b.CornerMin().Z(), b.CornerMax().X(), b.CornerMax().Z()
        print(f"x {-z1:7.2f}…{-z0:7.2f}  y {-x1:7.2f}…{-x0:7.2f}  ({x1 - x0:.2f} × {z1 - z0:.2f})")


if __name__ == "__main__":
    main(sys.argv[1])
