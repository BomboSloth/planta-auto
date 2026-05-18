#!/usr/bin/env python3
"""
Interfaz gráfica (tkinter) para el corte horizontal automático de nubes E57.
Ejecutar: python planta_gui.py
"""

from __future__ import annotations

import sys
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# Mismo directorio que planta_auto.py (por si se lanza desde otra carpeta)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from planta_auto import PlantaSliceConfig, __version__, run_planta_slice

LAST_ERROR_TXT = Path(__file__).resolve().parent / "planta_auto_last_error.txt"


def _parse_float(s: str, field: str) -> float:
    s = (s or "").strip().replace(",", ".")
    if not s:
        raise ValueError(f"El campo «{field}» está vacío.")
    return float(s)


def _parse_optional_float(s: str) -> float | None:
    s = (s or "").strip().replace(",", ".")
    return None if not s else float(s)


def _parse_int(s: str, field: str) -> int:
    s = (s or "").strip()
    if not s:
        raise ValueError(f"El campo «{field}» está vacío.")
    return int(s, 10)


def main() -> None:
    root = tk.Tk()
    root.title(f"Corte horizontal E57 · planta · v{__version__}")
    root.geometry("680x720")
    root.minsize(560, 580)

    if sys.platform == "win32":
        try:
            ttk.Style(root).theme_use("vista")
        except tk.TclError:
            pass

    var_e57 = tk.StringVar()
    var_out = tk.StringVar(value=str(Path.cwd() / "planta_slice_out"))
    var_axis = tk.StringVar(value="Z")
    var_lo = tk.StringVar(value="1.0")
    var_hi = tk.StringVar(value="1.2")
    var_voxel = tk.StringVar(value="0.05")
    var_floor_voxel = tk.StringVar(value="")
    var_png = tk.BooleanVar(value=True)
    var_dxf = tk.BooleanVar(value=False)
    var_aligned = tk.BooleanVar(value=False)
    var_bottom = tk.StringVar(value="12")
    var_ransac = tk.StringVar(value="4000")
    var_plane = tk.StringVar(value="0.07")
    var_hdot = tk.StringVar(value="0.88")
    var_out_voxel = tk.StringVar(value="0")
    var_seed = tk.StringVar(value="42")
    var_raster = tk.StringVar(value="2048")
    var_dxf_max = tk.StringVar(value="400000")

    frm = ttk.Frame(root, padding=10)
    frm.pack(fill=tk.BOTH, expand=True)
    for c in (0, 1, 2):
        frm.columnconfigure(c, weight=1)

    row = 0

    def add_file_row(label: str, var: tk.StringVar, browse_cmd) -> None:
        nonlocal row
        ttk.Label(frm, text=label).grid(row=row, column=0, sticky="nw", pady=(0, 4))
        lf = ttk.Frame(frm)
        lf.grid(row=row + 1, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        ttk.Entry(lf, textvariable=var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(lf, text="Examinar…", command=browse_cmd).pack(side=tk.RIGHT)
        row += 2

    def browse_e57() -> None:
        p = filedialog.askopenfilename(
            title="Archivo E57",
            filetypes=[("E57", "*.e57"), ("Todos", "*.*")],
        )
        if p:
            var_e57.set(p)

    def browse_out() -> None:
        p = filedialog.askdirectory(title="Carpeta de salida")
        if p:
            var_out.set(p)

    add_file_row("Archivo .e57", var_e57, browse_e57)
    add_file_row("Carpeta de salida", var_out, browse_out)

    ttk.Label(frm, text="Eje vertical en el archivo").grid(row=row, column=0, sticky="w")
    ttk.Combobox(
        frm, textvariable=var_axis, values=("Z", "Y", "X"), width=8, state="readonly"
    ).grid(row=row, column=1, sticky="w", padx=(6, 0))
    row += 1

    band = ttk.LabelFrame(frm, text="Banda de altura sobre el suelo (m)")
    band.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(10, 6))
    band.columnconfigure(1, weight=1)
    ttk.Label(band, text="Desde").grid(row=0, column=0, padx=6, pady=6)
    ttk.Entry(band, textvariable=var_lo, width=12).grid(row=0, column=1, sticky="w")
    ttk.Label(band, text="Hasta").grid(row=0, column=2, padx=6)
    ttk.Entry(band, textvariable=var_hi, width=12).grid(row=0, column=3, sticky="w", padx=(0, 12))
    row += 1

    base = ttk.LabelFrame(frm, text="Procesamiento base")
    base.grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
    base.columnconfigure(1, weight=1)
    r0 = 0
    ttk.Label(base, text="Voxel suelo / RANSAC (m)").grid(row=r0, column=0, padx=6, pady=4, sticky="w")
    ttk.Entry(base, textvariable=var_voxel, width=12).grid(row=r0, column=1, sticky="w", pady=4)
    ttk.Label(base, text="Opcional voxel suelo solo:").grid(row=r0 + 1, column=0, padx=6, pady=4, sticky="w")
    ttk.Entry(base, textvariable=var_floor_voxel, width=24).grid(
        row=r0 + 1, column=1, columnspan=2, sticky="w", pady=4
    )
    ttk.Label(base, text="(vacío = igual al anterior)").grid(row=r0 + 2, column=1, sticky="nw")
    chk_f = ttk.Frame(base)
    chk_f.grid(row=r0 + 3, column=0, columnspan=3, sticky="w", pady=(6, 2))
    ttk.Checkbutton(chk_f, text="Generar PNG (mapa densidad)", variable=var_png).pack(side=tk.LEFT, padx=6)
    ttk.Checkbutton(
        chk_f, text="DXF puntos AutoCAD (capa E57_RECORTE, vista planta)", variable=var_dxf
    ).pack(side=tk.LEFT, padx=16)
    chk_f2 = ttk.Frame(base)
    chk_f2.grid(row=r0 + 4, column=0, columnspan=3, sticky="w", pady=(2, 4))
    ttk.Checkbutton(
        chk_f2, text="Guardar nube alineada completa (.ply, puede ser muy grande)", variable=var_aligned
    ).pack(side=tk.LEFT, padx=6)
    row += 1

    adv = ttk.LabelFrame(frm, text="Opciones avanzadas")
    adv.grid(row=row, column=0, columnspan=3, sticky="ew", pady=8)
    pairs = [
        ("% suelo inferior (bottom)", var_bottom),
        ("Iteraciones RANSAC", var_ransac),
        ("Dist. al plano (m)", var_plane),
        ("|cos| mín. horizontal", var_hdot),
        ("Voxel salida banda (m)", var_out_voxel),
        ("Semilla RNG", var_seed),
        ("Resolución raster PNG", var_raster),
        ("Máximo puntos DXF", var_dxf_max),
    ]
    n_pair_rows = (len(pairs) + 1) // 2
    for i, (lab, vv) in enumerate(pairs):
        r = i // 2
        c_base = (i % 2) * 2
        ttk.Label(adv, text=lab).grid(row=r, column=c_base, padx=(8, 4), pady=4, sticky="e")
        ttk.Entry(adv, textvariable=vv, width=14).grid(
            row=r, column=c_base + 1, padx=(0, 12), pady=4, sticky="w"
        )

    hint = (
        "% suelo inferior: porcentaje de puntos más bajos tomados como candidatos a suelo para "
        "estimar plano horizontal. «Máximo puntos DXF»: si la banda supera ese número se submuestrea "
        "para mantener liviano el archivo en AutoCAD."
    )
    ttk.Label(adv, text=hint, wraplength=640, foreground="#444").grid(
        row=n_pair_rows, column=0, columnspan=4, sticky="w", padx=8, pady=(6, 8)
    )
    row += 1

    ttk.Label(frm, text="Registro").grid(row=row, column=0, columnspan=3, sticky="w", pady=(8, 2))
    row += 1
    log_wrap = ttk.Frame(frm)
    log_wrap.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(0, 8))
    log_wrap.columnconfigure(0, weight=1)
    log_wrap.rowconfigure(0, weight=1)
    frm.rowconfigure(row, weight=1)
    log_tb = tk.Text(log_wrap, height=12, wrap=tk.WORD, state="disabled", font=("Consolas", 9))
    log_sb = ttk.Scrollbar(log_wrap, command=log_tb.yview)
    log_tb.configure(yscrollcommand=log_sb.set)
    log_tb.grid(row=0, column=0, sticky="nsew")
    log_sb.grid(row=0, column=1, sticky="ns")
    row += 1

    bot = ttk.Frame(frm)
    bot.grid(row=row, column=0, columnspan=3, sticky="ew")
    bot.columnconfigure(1, weight=1)
    btn_run = ttk.Button(bot, text="Ejecutar corte")

    def log_line(msg: str) -> None:
        def _append() -> None:
            log_tb.configure(state="normal")
            log_tb.insert(tk.END, msg + "\n")
            log_tb.see(tk.END)
            log_tb.configure(state="disabled")

        root.after(0, _append)

    def build_config() -> PlantaSliceConfig:
        e57_raw = var_e57.get().strip()
        if not e57_raw:
            raise ValueError("Selecciona un archivo .e57.")
        e57 = Path(e57_raw)
        if not e57.exists():
            raise ValueError(f"No existe el archivo: {e57}")
        ov = _parse_float(var_out_voxel.get(), "Voxel salida banda")
        if ov < 0:
            raise ValueError("Voxel salida debe ser ≥ 0")
        fv = _parse_optional_float(var_floor_voxel.get())
        if fv is not None and fv <= 0:
            raise ValueError("Voxel suelo opcional debe ser positivo si lo indicas.")

        return PlantaSliceConfig(
            e57_file=e57,
            output_dir=Path(var_out.get().strip() or "."),
            vertical_axis=str(var_axis.get()),
            voxel_size=_parse_float(var_voxel.get(), "Voxel suelo / RANSAC"),
            floor_voxel_size=fv,
            bottom_percent=_parse_float(var_bottom.get(), "% suelo inferior"),
            ransac_iters=_parse_int(var_ransac.get(), "Iteraciones RANSAC"),
            plane_distance=_parse_float(var_plane.get(), "Dist. al plano"),
            horizontal_dot_min=_parse_float(var_hdot.get(), "|cos| mín."),
            slice_low=_parse_float(var_lo.get(), "Altura desde"),
            slice_high=_parse_float(var_hi.get(), "Altura hasta"),
            seed=_parse_int(var_seed.get(), "Semilla RNG"),
            write_png=bool(var_png.get()),
            raster_resolution=max(128, min(4096, _parse_int(var_raster.get(), "Resolución raster"))),
            output_voxel_size=ov,
            save_aligned_cloud=bool(var_aligned.get()),
            write_dxf=bool(var_dxf.get()),
            dxf_max_points=_parse_int(var_dxf_max.get(), "Máximo puntos DXF"),
        )

    running = threading.Event()

    def on_run() -> None:
        if running.is_set():
            return
        try:
            cfg = build_config()
        except ValueError as e:
            messagebox.showerror("Datos incompletos", str(e))
            return

        log_tb.configure(state="normal")
        log_tb.delete("1.0", tk.END)
        log_tb.configure(state="disabled")

        btn_run.configure(state="disabled")
        running.set()

        def worker() -> None:
            err: Exception | None = None
            err_tb = ""
            result = None
            try:
                result = run_planta_slice(cfg, log=log_line)
            except Exception as e:  # noqa: BLE001
                err = e
                err_tb = traceback.format_exc()

            def finish() -> None:
                running.clear()
                btn_run.configure(state="normal")
                if err is not None:
                    if err_tb:
                        log_line("")
                        log_line("----- Traceback (error al procesar la E57) -----")
                        for ln in err_tb.splitlines():
                            log_line(ln)
                    try:
                        LAST_ERROR_TXT.write_text(err_tb + f"\n# {repr(err)}\n", encoding="utf-8")
                        log_line("")
                        log_line(f"Este traceback también se guardó en:\n{LAST_ERROR_TXT}")
                    except OSError:
                        log_line("")
                        log_line("(No se pudo escribir el archivo de traceback; revisa el registro arriba)")
                    msg = (
                        f"{err}\n\n"
                        "Mira «Registro» en esta ventana, o el archivo:\n"
                        f"{LAST_ERROR_TXT}\n\n"
                        "Para ver error al abrir la ventana:\n"
                        "  abre CMD o PowerShell y ejecuta: py planta_gui.py"
                    )
                    messagebox.showerror("Error al procesar", msg)
                    return
                assert result is not None
                extra = ""
                if result.png_path is not None:
                    extra = f"\nPNG: {result.png_path}"
                if result.dxf_path is not None:
                    extra += f"\nDXF ({result.dxf_points_written:,} puntos): {result.dxf_path}"
                messagebox.showinfo(
                    "Listo",
                    f"Puntos importados: {result.imported_points:,}\n"
                    f"Puntos en la banda: {result.slice_points:,}\n"
                    f"PLY: {result.slice_path}"
                    + extra,
                )

            root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    btn_run.configure(command=on_run)
    btn_run.pack(side=tk.LEFT, pady=(0, 8))
    ttk.Label(
        bot,
        text=(
            "Puede tardar varios minutos en escenas grandes. No cierres la ventana hasta que termine el proceso."
        ),
        wraplength=520,
        foreground="#555",
    ).pack(side=tk.LEFT, padx=(16, 0), anchor="w")

    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"\nERROR al abrir la GUI: {exc}", file=sys.stderr)
        try:
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror(
                "Corte horizontal E57",
                "No se pudo abrir la ventana.\n\n"
                f"{exc}\n\n"
                "Si falta librerías, instala desde la carpeta planta_auto:\n"
                "  python -m pip install -r requirements.txt",
            )
            r.destroy()
        except Exception:
            input("\nPulsa Enter para cerrar…")
