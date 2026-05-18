#!/usr/bin/env python3
"""
Automatic horizontal slice from E57 terrestrial scans (~work-plane height).

Version 2.0.0-dev — desarrollo activo (siguientes fases / CAD mejorado).
Para el kit estable «solo puntos» v1, usa ../planta_auto_v1.0_snapshot o `git checkout v1.0.0`.

Pipeline (heredado v1 — recorte horizontal, PLY/PNG/DXF opcionales como referencia puntos):
Merge scans -> voxel downsampling -> infer floor plane (RANSAC, near-horizontal)
 -> rotate so UP is Z -> shift so floor ~= 0 -> keep points between slice heights
 -> write PLY (XY as plan) and optional raster PNG / DXF (Phase A CAD).

Example:
  python planta_auto.py escaneo.e57 -o ./salidas --png --dxf

Interfaz gráfica (ejecutar desde esta carpeta, o usar Abrir_GUI_Corte_Planta.bat):
  cd planta_auto
  python planta_gui.py

La nube de corte usa la resolución original de la E57; el voxel solo reduce
puntos para encontrar el plano del suelo (--voxel-size).

AutoCAD DXF opcional (Fase A): mismas coordenadas XY que el recorte PLY en la
capa E57_RECORTE; puntos con Z=0 para trabajar el dibujo como planta.
"""

from __future__ import annotations

__version__ = "2.0.0-dev"

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from pye57 import E57
except ImportError as e:  # pragma: no cover
    raise SystemExit("Falta pye57. Instala con: pip install -r requirements.txt") from e


def _reorder_vertical_last(xyz: np.ndarray, vertical: str) -> np.ndarray:
    """Map axes so computing column index 2 is 'up'."""
    m = {"X": 0, "Y": 1, "Z": 2}
    vi = m[vertical.upper()]
    horiz = [i for i in (0, 1, 2) if i != vi]
    # horizontal order deterministic: ascending original axis index except vertical moved last
    order = tuple(horiz + [vi])
    return xyz[:, order].astype(np.float64, copy=False)


def load_e57_points(path: Path) -> np.ndarray:
    reader = E57(str(path.resolve()))
    try:
        n_scans = int(reader.scan_count)
        chunks: list[np.ndarray] = []
        for idx in range(n_scans):
            scan = reader.read_scan(idx, ignore_missing_fields=True)
            cx = scan.get("cartesianX")
            if cx is None:
                cx = scan.get("cartesianx")
            cy = scan.get("cartesianY")
            if cy is None:
                cy = scan.get("cartesiany")
            cz = scan.get("cartesianZ")
            if cz is None:
                cz = scan.get("cartesianz")
            if cx is None or cy is None or cz is None:
                continue
            x = np.asarray(cx, dtype=np.float64).reshape(-1)
            y = np.asarray(cy, dtype=np.float64).reshape(-1)
            z = np.asarray(cz, dtype=np.float64).reshape(-1)
            mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if mask.any():
                chunks.append(np.column_stack([x[mask], y[mask], z[mask]]))
        if not chunks:
            raise RuntimeError(f"No leí puntos válidos desde {path}")
        merged = np.vstack(chunks)
        finite = merged[np.isfinite(merged).all(axis=1)]
        if finite.shape[0] == 0:
            raise RuntimeError("La nube quedó vacía tras filtrar NaN.")
        return finite
    finally:
        reader.close()


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxel centers (mean coordinate per voxel) for reproducible thinning."""
    voxel_size_f = float(np.asarray(voxel_size, dtype=np.float64).reshape(-1)[0])
    if points.shape[0] == 0 or voxel_size_f <= 0:
        return points.copy()
    inv = 1.0 / voxel_size_f
    keys = np.floor(points * inv).astype(np.int64)
    uniq, inv_idx = np.unique(keys, axis=0, return_inverse=True)
    n = uniq.shape[0]
    sums = np.zeros((n, 3), dtype=np.float64)
    counts = np.bincount(inv_idx, minlength=n).astype(np.float64)[:, np.newaxis]
    for d in range(3):
        sums[:, d] = np.bincount(inv_idx, weights=points[:, d], minlength=n)
    counts = np.maximum(counts, 1.0)
    return sums / counts


def fit_plane_three_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n)
    if ln < 1e-12:
        return np.zeros(3), 1e18
    n = n / ln
    d = -np.dot(n, a)
    return n, d


def ransac_floor_plane(
    points: np.ndarray,
    *,
    rng: np.random.Generator,
    iterations: int,
    dist_thresh: float,
    up: np.ndarray,
    min_horizontal_dot: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Return unit normal (pointing upward w.r.t `up`), d in n·x + d = 0, mask of inliers.
    """
    n_pts = points.shape[0]
    if n_pts < 3:
        raise RuntimeError("Muy pocos puntos para RANSAC.")
    best_inliers = None
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    best_count = -1
    up_unit = np.asarray(up, dtype=np.float64).reshape(3,)
    up_unit = up_unit / np.linalg.norm(up_unit)

    for _ in range(iterations):
        i, j, k = rng.choice(n_pts, size=3, replace=False)
        n, d = fit_plane_three_points(points[i], points[j], points[k])
        abs_dot = abs(float(np.dot(n, up_unit)))
        if abs_dot < min_horizontal_dot:
            continue
        if np.dot(n, up_unit) < 0:
            n = -n
            d = -d
        dists = np.abs(points @ n + d)
        inliers = dists <= dist_thresh
        c = int(inliers.sum())
        if c > best_count:
            best_count = c
            best_n = n
            best_d = d
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        raise RuntimeError(
            "No se encontró plano cercano horizontal. "
            "Prueba --bottom-percent mayor, menor voxel, otro --vertical-axis o --plane-distance."
        )
    refined = refine_plane(points[best_inliers])
    rn, rd = refined
    if np.dot(rn, up_unit) < 0:
        rn = -rn
        rd = -rd
    dists_r = np.abs(points @ rn + rd)
    inliers_final = dists_r <= dist_thresh * 1.05
    return rn, rd, inliers_final


def refine_plane(pts: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = pts.mean(axis=0)
    xc = pts - centroid
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    n = vt[-1]
    ln = np.linalg.norm(n)
    if ln < 1e-14:
        n = np.array([0.0, 0.0, 1.0])
        d = float(-centroid @ n)
        return n, d
    n = n / ln
    d = float(-n @ centroid)
    return n, d


def rotation_floor_to_horizontal(n: np.ndarray, target_up: np.ndarray) -> np.ndarray:
    """3x3 R such that (R @ n_col) aligns with target_up (column vectors). Row points: pts @ R.T"""
    target = np.asarray(target_up, dtype=np.float64).reshape(3,)
    target = target / np.linalg.norm(target)
    a = np.asarray(n, dtype=np.float64).reshape(3,)
    a = a / np.linalg.norm(a)
    dot = np.clip(np.dot(a, target), -1.0, 1.0)
    crossv = np.cross(a, target)
    if np.linalg.norm(crossv) < 1e-14:
        if dot > 0.0:
            return np.eye(3)
        perp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(a, perp))) > 0.85:
            perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, perp)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    axis = crossv / np.linalg.norm(crossv)
    ang = np.arccos(dot)
    return Rotation.from_rotvec(axis * ang).as_matrix()


def write_ply_ascii(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nverts = int(points.shape[0])
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {nverts}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    buf = "\n".join(lines) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(buf)
        if nverts > 0:
            np.savetxt(fh, points, fmt="%.6f")


def rasterize_xy(points_xy: np.ndarray, grid_px: int, _dpi: float = 150.0) -> np.ndarray:
    if points_xy.shape[0] < 10:
        return np.zeros((grid_px, grid_px), dtype=np.float32)
    xmin, ymin = points_xy.min(axis=0)
    xmax, ymax = points_xy.max(axis=0)
    pad = 0.05 * max(xmax - xmin, ymax - ymin, 1.0)
    xmin -= pad
    xmax += pad
    ymin -= pad
    ymax += pad
    H, _, _ = np.histogram2d(
        points_xy[:, 1],
        points_xy[:, 0],
        bins=grid_px,
        range=[[ymin, ymax], [xmin, xmax]],
    )
    H = np.log1p(H.T).astype(np.float32)
    hmax = float(H.max())
    if hmax <= 0:
        hmax = 1.0
    H = H / hmax
    return H


def write_slice_dxf(
    path: Path,
    slice_xyz: np.ndarray,
    rng: np.random.Generator,
    *,
    max_points: int,
    layer: str = "E57_RECORTE",
) -> int:
    """
    Fase A CAD: exporta la banda como puntos DXF (XY idénticos al PLY; Z=0 planta).
    Devuelve cuántos puntos se escribieron (tras posible submuestreo).
    """
    try:
        import ezdxf
        from ezdxf import units
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Falta ezdxf. Instala con: pip install ezdxf") from e

    pts = np.asarray(slice_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("La banda debe ser Nx3 (o al menos Nx2).")
    n = int(pts.shape[0])
    if n == 0:
        return 0

    max_p = max(1, int(max_points))
    if n > max_p:
        idx = rng.choice(n, size=max_p, replace=False)
        pts = pts[idx]
        n = max_p

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.M
    doc.layers.add(layer, color=4)
    msp = doc.modelspace()

    xy = pts[:, :2]
    for i in range(n):
        msp.add_point((float(xy[i, 0]), float(xy[i, 1]), 0.0), dxfattribs={"layer": layer})

    doc.saveas(str(path))
    return n


@dataclass(frozen=True)
class PlantaSliceConfig:
    e57_file: Path
    output_dir: Path
    vertical_axis: str = "Z"
    voxel_size: float = 0.05
    floor_voxel_size: float | None = None
    bottom_percent: float = 12.0
    ransac_iters: int = 4000
    plane_distance: float = 0.07
    horizontal_dot_min: float = 0.88
    slice_low: float = 1.0
    slice_high: float = 1.2
    seed: int = 42
    write_png: bool = False
    raster_resolution: int = 2048
    output_voxel_size: float = 0.0
    save_aligned_cloud: bool = False
    write_dxf: bool = False
    dxf_max_points: int = 400_000


@dataclass
class PlantaSliceResult:
    imported_points: int
    slice_points: int
    slice_path: Path
    png_path: Path | None
    aligned_path: Path | None
    dxf_path: Path | None
    dxf_points_written: int


def _to_scalar_float(val: object, field: str = "valor") -> float:
    """Convierte a float escalar; evita `if x` / `x < y` ambiguos con ndarrays."""
    arr = np.asarray(val, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"Se esperaba un solo número en «{field}», no forma {arr.shape}.")
    out = float(arr.flat[0])
    if not np.isfinite(out):
        raise ValueError(f"«{field}» debe ser un número finito.")
    return out


def _to_scalar_int(val: object, field: str = "valor") -> int:
    return int(_to_scalar_float(val, field))


def run_planta_slice(
    cfg: PlantaSliceConfig,
    log: Callable[[str], None] | None = None,
) -> PlantaSliceResult:
    """Ejecuta el pipeline y escribe archivos. Emite mensajes con `log` (p. ej. print) si se pasa."""

    def emit(msg: str) -> None:
        if log is not None:
            log(msg)

    slice_lo = _to_scalar_float(cfg.slice_low, "slice_low")
    slice_hi = _to_scalar_float(cfg.slice_high, "slice_high")
    if slice_hi <= slice_lo:
        raise ValueError("La altura máxima del corte debe ser mayor que la mínima.")

    voxel_sz = _to_scalar_float(cfg.voxel_size, "voxel_size")
    floor_vox = (
        None if cfg.floor_voxel_size is None else _to_scalar_float(cfg.floor_voxel_size, "floor_voxel_size")
    )
    fvox = floor_vox if floor_vox is not None else voxel_sz
    bottom_pct = _to_scalar_float(cfg.bottom_percent, "bottom_percent")
    ransac_n = max(10, _to_scalar_int(cfg.ransac_iters, "ransac_iters"))
    plane_dist = _to_scalar_float(cfg.plane_distance, "plane_distance")
    horizontal_dot = _to_scalar_float(cfg.horizontal_dot_min, "horizontal_dot_min")
    output_vox = _to_scalar_float(cfg.output_voxel_size, "output_voxel_size")
    raster_res = max(128, min(4096, _to_scalar_int(cfg.raster_resolution, "raster_resolution")))
    seed_i = _to_scalar_int(cfg.seed, "seed")
    dxf_max_pts = max(1000, min(5_000_000, _to_scalar_int(cfg.dxf_max_points, "dxf_max_points")))

    rng = np.random.default_rng(seed_i)

    xyz = load_e57_points(Path(cfg.e57_file))
    emit(f"Puntos importados: {xyz.shape[0]:,} (todos los scans de la E57)")
    xyz = _reorder_vertical_last(xyz, cfg.vertical_axis)
    up_eff = np.array([0.0, 0.0, 1.0])

    voxel_all = voxel_downsample(xyz, voxel_sz)
    zb = voxel_all[:, 2]
    z_cut = np.percentile(zb, bottom_pct)
    floor_candidates = voxel_all[zb <= z_cut]

    floor_ds = voxel_downsample(floor_candidates, fvox) if floor_candidates.shape[0] else voxel_all[:1000]
    if floor_ds.shape[0] < 200:
        floor_ds = voxel_downsample(voxel_all, fvox)

    plane_n, _plane_d, inliers_floor = ransac_floor_plane(
        floor_ds,
        rng=rng,
        iterations=ransac_n,
        dist_thresh=plane_dist,
        up=up_eff,
        min_horizontal_dot=horizontal_dot,
    )

    R = rotation_floor_to_horizontal(plane_n, np.array([0.0, 0.0, 1.0]))
    floor_rot = floor_ds @ R.T
    if bool(np.any(inliers_floor)):
        z_ref = float(np.median(floor_rot[inliers_floor, 2]))
    else:
        z_ref = float(np.percentile(floor_rot[:, 2], 5))

    aligned_xyz = xyz @ R.T
    aligned_xyz[:, 2] -= z_ref

    band = (aligned_xyz[:, 2] >= slice_lo) & (aligned_xyz[:, 2] <= slice_hi)
    slice_pts = aligned_xyz[band]
    if output_vox > 0:
        slice_pts = voxel_downsample(slice_pts, output_vox)
    stem = Path(cfg.e57_file).stem
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slice_path = out_dir / f"{stem}_slice_{slice_lo:.2f}-{slice_hi:.2f}m.ply"
    write_ply_ascii(slice_path, slice_pts)
    emit(f"Puntos banda [{slice_lo}, {slice_hi}] m sobre suelo (~): {slice_pts.shape[0]:,}")
    if slice_pts.shape[0] == 0:
        emit(
            "Banda vacía: prueba ampliar alturas de corte, "
            "o ajustar %% suelo bajo / distancia al plano si el suelo no encaja."
        )
    emit(f"PLY (planta en XY, Z~altura sobre suelo) -> {slice_path.resolve()}")

    aligned_path: Path | None = None
    if cfg.save_aligned_cloud:
        aligned_path = out_dir / f"{stem}_aligned_floorZ.ply"
        write_ply_ascii(aligned_path, aligned_xyz)
        emit(f"Nube alignada -> {aligned_path.resolve()}")

    png_path: Path | None = None
    if cfg.write_png:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            emit("matplotlib no instalado; no se generó PNG.")
        else:
            if slice_pts.shape[0] < 20:
                emit("Muy pocos puntos para PNG; revisa alturas.")
            xy = slice_pts[:, :2]
            density = rasterize_xy(xy, raster_res, 150.0)
            png_path = out_dir / f"{stem}_planta_slice.png"
            fig = plt.figure(figsize=(density.shape[1] / 150.0, density.shape[0] / 150.0), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(density, cmap="inferno", origin="lower")
            ax.axis("off")
            plt.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            emit(f"Raster -> {png_path.resolve()}")

    dxf_path: Path | None = None
    dxf_written = 0
    if cfg.write_dxf:
        if slice_pts.shape[0] == 0:
            emit("DXF omitido: banda sin puntos.")
        else:
            try:
                dxf_path = out_dir / f"{stem}_slice_{slice_lo:.2f}-{slice_hi:.2f}m.dxf"
                dxf_written = write_slice_dxf(
                    dxf_path, slice_pts, rng, max_points=dxf_max_pts, layer="E57_RECORTE"
                )
                emit(
                    f"DXF para AutoCAD — unidades metros, capa E57_RECORTE, vista planta (Z=0): "
                    f"{dxf_written:,} puntos -> {dxf_path.resolve()}"
                )
                orig = int(slice_pts.shape[0])
                if dxf_written < orig:
                    emit(f"(DXF submuestreado respecto a la banda actual {orig:,}; límite dxf_max_points={dxf_max_pts:,})")
            except (RuntimeError, OSError, ValueError) as ex:
                emit(f"No se generó DXF: {ex}")
                dxf_path = None
                dxf_written = 0

    return PlantaSliceResult(
        imported_points=int(xyz.shape[0]),
        slice_points=int(slice_pts.shape[0]),
        slice_path=slice_path,
        png_path=png_path,
        aligned_path=aligned_path,
        dxf_path=dxf_path,
        dxf_points_written=int(dxf_written),
    )


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("-V", "--version"):
        print(__version__)
        return 0
    p = argparse.ArgumentParser(description="Corte horizontal automático desde E57.")
    p.add_argument("e57_file", type=Path, help="Ruta .e57")
    p.add_argument("-o", "--output-dir", type=Path, default=Path("./planta_slice_out"), help="Carpeta de salida")
    p.add_argument("--vertical-axis", choices=("X", "Y", "Z"), default="Z", help="Eje 'arriba' en el archivo")
    p.add_argument("--voxel-size", type=float, default=0.05, help="Metro; submuestreo espacial inicial")
    p.add_argument("--floor-voxel-size", type=float, default=None,
                   help="Opcional metro; voxel antes de RANSAC (default = voxel-size)")
    p.add_argument("--bottom-percent", type=float, default=12.0,
                   help="%% de puntos más bajos (en eje UP) candidatos suelo")
    p.add_argument("--ransac-iters", type=int, default=4000)
    p.add_argument("--plane-distance", type=float, default=0.07, help="Inlier max distancia al plano (m)")
    p.add_argument("--horizontal-dot-min", type=float, default=0.88, help="|cos(plan normal, UP)| mínimo")
    p.add_argument("--slice-low", type=float, default=1.0)
    p.add_argument("--slice-high", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--png", action="store_true", help="Generar vista raster PNG (~planta)")
    p.add_argument("--raster-resolution", type=int, default=2048)
    p.add_argument("--output-voxel-size", type=float, default=0.0,
                   help="Opcional: submuestrear solo la banda final (m); 0=precisión completa")
    p.add_argument("--save-aligned-cloud", action="store_true",
                   help="Guardar también nube alignada completa (.ply, puede ser muy pesada)")
    p.add_argument("--dxf", action="store_true", help="Exportar DXF de puntos para AutoCAD (planta, Z=0)")
    p.add_argument("--dxf-max-points", type=int, default=400_000,
                   help="Submuestreo aleatorio DXF si hay más puntos (autocad puede ir lento)")
    args = p.parse_args()

    cfg = PlantaSliceConfig(
        e57_file=Path(args.e57_file),
        output_dir=Path(args.output_dir),
        vertical_axis=args.vertical_axis,
        voxel_size=args.voxel_size,
        floor_voxel_size=args.floor_voxel_size,
        bottom_percent=args.bottom_percent,
        ransac_iters=args.ransac_iters,
        plane_distance=args.plane_distance,
        horizontal_dot_min=args.horizontal_dot_min,
        slice_low=args.slice_low,
        slice_high=args.slice_high,
        seed=args.seed,
        write_png=bool(args.png),
        raster_resolution=args.raster_resolution,
        output_voxel_size=args.output_voxel_size,
        save_aligned_cloud=bool(args.save_aligned_cloud),
        write_dxf=bool(args.dxf),
        dxf_max_points=int(args.dxf_max_points),
    )
    try:
        run_planta_slice(cfg, log=print)
    except Exception as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
