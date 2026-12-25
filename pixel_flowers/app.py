"""Pixel Flowers: generate a flower, a bouquet or a field (with wind), tweak the pixel-art look, save.

    python app.py

    python app.py --selftest   # render every scene without a window, exit 0 if it all works

Keys: Space = new seed, Left/Right = previous/next seed, Ctrl+S = save PNG, Ctrl+G = save GIF (field + wind).

Runs on the ONNX runtime (runtime.py, CPU only): no torch needed, same pictures on every machine.
Generation runs in a worker thread so the window never freezes; style changes (colors, outline,
background...) only re-draw the flowers already generated, so they're instant.
"""
import queue
import random
import sys
import tempfile
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import numpy as np
import sv_ttk
from PIL import Image, ImageTk

from backgrounds import PICTURES, finish, haze_color
from config import CLASSES
from runtime import FlowerModel, weights_dir
from scenes import FPS, LOOP_SECONDS, SCENES, SpriteBank, frames, make_layout, scene_labels

SOLID = {"Transparent": None, "Black": (0, 0, 0), "White": (255, 255, 255)}
CUSTOM = "Custom color..."
SAVE_SCALES = [4, 8, 12, 16]
FIELD_HORIZON = 0.42
SELFTEST_LOG = Path(tempfile.gettempdir()) / "pixel_flowers_selftest.log"


def picture_label(name):
    return name.replace("_", " ").capitalize()


def resource(*parts):
    base = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    return base.joinpath(*parts)


class PixelFlowersApp:
    def __init__(self, root, model):
        self.root = root
        root.title("Pixel Flowers")
        root.minsize(940, 640)
        sv_ttk.set_theme("dark")
        self.model = model
        self.has_judge = model.judge is not None

        self.heads = None          # smooth heads of the last generation
        self.heads_key = None      # (scene, classes, seed, best_of, truncation) the heads belong to
        self.layout = None         # positions / sizes for the heads (scenes.make_layout)
        self.bank = None           # their sprites in the current style (scenes.SpriteBank)
        self.output = None         # last shown frame, for saving
        self.custom_color = (250, 228, 196)
        self.results = queue.Queue()
        self.job_ids = {"generate": 0, "restyle": 0}  # per kind: results of older jobs are dropped
        self.anim_job = None
        self.anim_start = time.monotonic()
        self._checker = None

        self.backgrounds = list(SOLID) + [picture_label(p) for p in PICTURES] + [CUSTOM]
        self.picture_names = {picture_label(p): p for p in PICTURES}

        side = ttk.Frame(root, padding=(16, 12))
        side.pack(side=tk.LEFT, fill=tk.Y)
        self.build_sidebar(side)
        meta = model.meta
        ttk.Label(side, text=f"GAN {meta['arch']} · step {meta['step']} · {meta['size']}px · CPU",
                  foreground="gray").pack(side=tk.BOTTOM, anchor="w")

        view = ttk.Frame(root, padding=(0, 12, 12, 12))
        view.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(view, highlightthickness=0, bg="#1c1c1c")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _: self.show())
        self.status = ttk.Label(view, text="", foreground="gray")
        self.status.pack(anchor="w", pady=(6, 0))

        root.bind("<space>", lambda e: self.random_seed() if not self.typing(e) else None)
        root.bind("<Left>", lambda e: self.step_seed(-1) if not self.typing(e) else None)
        root.bind("<Right>", lambda e: self.step_seed(1) if not self.typing(e) else None)
        root.bind("<Control-s>", lambda _: self.save())
        root.bind("<Control-g>", lambda _: self.save_gif())
        root.after(50, self.poll)
        self.generate()

    # ---------- layout

    def build_sidebar(self, side):
        section = lambda text: ttk.Label(side, text=text, font=("", 10, "bold")).pack(anchor="w", pady=(10, 4))

        section("Scene")
        self.scene_var = tk.StringVar(value="single")
        row = ttk.Frame(side)
        row.pack(fill=tk.X)
        for scene in SCENES:
            ttk.Radiobutton(row, text=scene.capitalize(), variable=self.scene_var, value=scene,
                            style="Toggle.TButton", command=self.scene_changed).pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.wind_var = tk.BooleanVar(value=True)
        self.wind_check = ttk.Checkbutton(side, text="Wind (field)", variable=self.wind_var, style="Switch.TCheckbutton",
                                          command=self.wind_changed)
        self.wind_check.pack(anchor="w", pady=(6, 0))

        section("Flowers")
        self.class_vars = {}
        grid = ttk.Frame(side)
        grid.pack(fill=tk.X)
        for i, name in enumerate(CLASSES):
            var = tk.BooleanVar(value=i == 0)
            self.class_vars[name] = var
            ttk.Checkbutton(grid, text=name.capitalize(), variable=var,
                            command=lambda n=name: self.classes_changed(n)).grid(row=i // 2, column=i % 2, sticky="w")

        section("Seed")
        row = ttk.Frame(side)
        row.pack(fill=tk.X)
        self.seed_var = tk.IntVar(value=0)
        ttk.Button(row, text="◀", width=2, command=lambda: self.step_seed(-1)).pack(side=tk.LEFT)
        entry = ttk.Entry(row, textvariable=self.seed_var, width=8, justify="center")
        entry.pack(side=tk.LEFT, padx=4)
        entry.bind("<Return>", lambda _: self.generate())
        ttk.Button(row, text="▶", width=2, command=lambda: self.step_seed(1)).pack(side=tk.LEFT)
        ttk.Button(row, text="Random", command=self.random_seed).pack(side=tk.LEFT, padx=(4, 0), fill=tk.X, expand=True)

        section("Style")
        self.grid_var = tk.IntVar(value=32)
        self.colors_var = tk.IntVar(value=12)
        self.sharp_var = tk.DoubleVar(value=0.6)
        self.flatten_var = tk.DoubleVar(value=0.4)
        self.lines_var = tk.DoubleVar(value=0.4)
        self.grid_scale = self.slider(side, "Pixel grid (single)", self.grid_var, 16, 64, self.relayout)
        self.slider(side, "Colors per flower", self.colors_var, 2, 32, self.restyle)
        self.slider(side, "Flatten texture", self.flatten_var, 0.0, 1.0, self.restyle, digits=1)
        self.slider(side, "Petal lines", self.lines_var, 0.0, 1.0, self.restyle, digits=1)
        self.slider(side, "Sharpness", self.sharp_var, 0.0, 2.0, self.restyle, digits=1)
        self.outline_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Outline", variable=self.outline_var, style="Switch.TCheckbutton",
                        command=self.restyle).pack(anchor="w", pady=(4, 0))

        section("Background")
        self.bg_var = tk.StringVar(value="Meadow" if "meadow" in PICTURES else "Black")
        bg = ttk.Combobox(side, textvariable=self.bg_var, values=self.backgrounds, state="readonly")
        bg.pack(fill=tk.X)
        bg.bind("<<ComboboxSelected>>", lambda _: self.background_changed())

        section("Quality")
        self.best_of_var = tk.IntVar(value=4 if self.has_judge else 1)
        self.trunc_var = tk.DoubleVar(value=0.0)
        best = self.slider(side, "Best of N (judge picks)", self.best_of_var, 1, 16, self.generate)
        if not self.has_judge:
            best.state(["disabled"])
        self.slider(side, "Truncation (0 = off)", self.trunc_var, 0.0, 2.0, self.generate, digits=1)

        row = ttk.Frame(side)
        row.pack(fill=tk.X, pady=(14, 0))
        self.scale_var = tk.StringVar(value="×8")
        ttk.Combobox(row, textvariable=self.scale_var, values=[f"×{s}" for s in SAVE_SCALES], width=4,
                     state="readonly").pack(side=tk.LEFT)
        ttk.Button(row, text="Save PNG", style="Accent.TButton", command=self.save).pack(
            side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
        self.gif_button = ttk.Button(side, text="Save wind GIF", command=self.save_gif)
        self.gif_button.pack(fill=tk.X, pady=(6, 0))
        self.scene_changed(generate=False)

    def slider(self, parent, label, var, lo, hi, on_release, digits=0):
        """Label with the current value + a slider that acts when released (not on every tick)."""
        head = ttk.Frame(parent)
        head.pack(fill=tk.X)
        ttk.Label(head, text=label).pack(side=tk.LEFT)
        value = ttk.Label(head, foreground="gray")
        value.pack(side=tk.RIGHT)
        fmt = (lambda v: f"{float(v):.{digits}f}") if digits else (lambda v: str(int(float(v))))
        scale = ttk.Scale(parent, from_=lo, to=hi, variable=var,
                          command=lambda v: (var.set(round(float(v), digits) if digits else int(float(v))),
                                             value.config(text=fmt(v))))
        scale.pack(fill=tk.X, pady=(0, 3))
        scale.bind("<ButtonRelease-1>", lambda _: on_release())
        value.config(text=fmt(var.get()))
        return scale

    @staticmethod
    def typing(event):
        return isinstance(event.widget, (tk.Entry, ttk.Entry))

    # ---------- events

    def classes(self):
        return [name for name, var in self.class_vars.items() if var.get()]

    def classes_changed(self, name):
        if self.scene_var.get() == "single":   # one flower = one class: behave like radio buttons
            for other, var in self.class_vars.items():
                var.set(other == name)
        if not self.classes():                 # never allow an empty selection
            self.class_vars[name].set(True)
        self.generate()

    def scene_changed(self, generate=True):
        scene = self.scene_var.get()
        self.grid_scale.state(["!disabled"] if scene == "single" else ["disabled"])
        self.wind_check.state(["!disabled"] if scene == "field" else ["disabled"])
        self.gif_button.state(["!disabled"] if scene == "field" else ["disabled"])
        if scene == "single" and len(self.classes()) > 1:
            first = self.classes()[0]
            for name, var in self.class_vars.items():
                var.set(name == first)
        if generate:
            self.generate()

    def wind_changed(self):
        self.anim_start = time.monotonic()
        self.render()

    def background_changed(self):
        if self.bg_var.get() == CUSTOM:
            rgb, _ = colorchooser.askcolor(color="#%02x%02x%02x" % self.custom_color, parent=self.root)
            if rgb:
                self.custom_color = tuple(int(v) for v in rgb)
        self.render()

    def random_seed(self):
        self.seed_var.set(random.randint(0, 99_999))
        self.generate()

    def step_seed(self, delta):
        self.seed_var.set(max(0, self.safe_seed() + delta))
        self.generate()

    def safe_seed(self):
        try:
            return int(self.seed_var.get())
        except (tk.TclError, ValueError):
            return 0

    # ---------- background jobs (worker threads): generation, and re-flattening when "Flatten" moves

    def start_job(self, kind, work, done, status):
        """Run work() in a thread; done(result, seconds) runs on the main thread, unless a newer job
        of the same kind was started meanwhile."""
        self.job_ids[kind] += 1
        job_id = self.job_ids[kind]
        self.status.config(text=status)

        def run():
            start = time.time()
            try:
                self.results.put((kind, job_id, done, work(), time.time() - start, None))
            except Exception as e:  # shown in the status bar instead of dying silently in the thread
                self.results.put((kind, job_id, done, None, 0, e))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, job_id, done, result, seconds, error = self.results.get_nowait()
                if job_id != self.job_ids[kind]:
                    continue
                if error is not None:
                    self.status.config(text=f"{kind} failed: {error}")
                    continue
                try:
                    done(result, seconds)
                except Exception as e:  # keep polling: an uncaught error here would stop every later job
                    traceback.print_exc()
                    self.status.config(text=f"{kind} failed: {e}")
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def generate(self):
        key = (self.scene_var.get(), tuple(self.classes()), self.safe_seed(),
               int(self.best_of_var.get()), float(self.trunc_var.get()) or None)
        if key == self.heads_key:
            return self.render()
        style = self.style()  # read the Tk variables here: the worker thread must not touch Tk

        def work():
            scene, classes, seed, best_of, truncation = key
            heads = self.model.heads(scene_labels(scene, list(classes)), seed, best_of, truncation)
            bank = SpriteBank(heads, style)
            bank.prepare_all()  # the slow per-head flattening, off the main thread
            return key, bank
        self.start_job("generate", work, self.generated, "generating...")

    def generated(self, result, seconds):
        key, bank = result
        self.job_ids["restyle"] += 1  # a pending re-flatten was for the old flowers
        self.heads, self.heads_key, self.bank = bank.heads, key, bank
        self.relayout()  # before restyle(): it renders, and the old layout may use more heads than this bank has
        if self.style() != bank.style:  # a slider moved while generating
            self.restyle()
        n = len(bank.heads)
        self.status.config(text=f"{n} flower{'s' * (n > 1)} generated in {seconds:.2f}s · seed {key[2]}")

    # ---------- drawing (main thread)

    def style(self):
        return dict(colors=int(self.colors_var.get()), outline=self.outline_var.get(),
                    sharpness=float(self.sharp_var.get()), lines=float(self.lines_var.get()),
                    flatten=float(self.flatten_var.get()))

    def relayout(self):
        if self.heads is None:
            return
        scene, classes, seed, _, _ = self.heads_key
        self.layout = make_layout(scene, scene_labels(scene, list(classes)), seed, grid=int(self.grid_var.get()),
                                  horizon=FIELD_HORIZON)
        self.render()

    def restyle(self):
        if self.bank is None:
            return
        style = self.style()
        if style["flatten"] == self.bank.style["flatten"]:
            self.bank.restyle(style)  # sprites only: quick
            return self.render()
        heads = self.heads

        def work():
            bank = SpriteBank(heads, style)
            bank.prepare_all()
            return bank

        def done(bank, seconds):
            if bank.heads is self.heads:
                self.bank = bank
                self.render()
                self.status.config(text=f"re-flattened in {seconds:.2f}s")
        self.start_job("restyle", work, done, "flattening...")

    def background(self):
        choice = self.bg_var.get()
        if choice == CUSTOM:
            return self.custom_color
        if choice in self.picture_names:
            return self.picture_names[choice]
        return SOLID[choice]

    def animating(self):
        return self.layout is not None and self.layout.animated and self.wind_var.get()

    def frame(self, t):
        """One finished frame (background included) at time t (None = still)."""
        background = self.background()
        horizon = self.layout.horizon
        haze = haze_color(background, self.layout.size, horizon) if horizon else None
        scene = Image.fromarray(self.layout.render(self.bank, t, haze), "RGBA")
        return finish(scene, background, horizon)

    def render(self):
        if self.layout is None:
            return
        if self.anim_job is not None:
            self.root.after_cancel(self.anim_job)
            self.anim_job = None
        if self.animating():
            self.tick()
        else:
            self.output = self.frame(None if self.layout.animated else 0.0)
            self.show()

    def tick(self):
        t = (time.monotonic() - self.anim_start) % LOOP_SECONDS
        self.output = self.frame(t)
        self.show()
        self.anim_job = self.root.after(int(1000 / FPS), self.tick)

    def checker(self, size):
        """Light grey checkerboard behind transparent images (cached per size)."""
        if self._checker is None or self._checker.size != size:
            tile = 16
            ys, xs = np.mgrid[0:size[1], 0:size[0]]
            board = np.where(((xs // tile + ys // tile) % 2)[..., None] == 0, 240, 200).astype(np.uint8)
            self._checker = Image.fromarray(np.repeat(board, 3, axis=2))
        return self._checker.copy()

    def show(self):
        """Largest whole-number zoom that fits the canvas, so every art pixel stays a crisp square."""
        if self.output is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = max(1, min(cw // self.output.width, ch // self.output.height))
        preview = self.output.resize((self.output.width * zoom, self.output.height * zoom), Image.Resampling.NEAREST)
        if preview.mode == "RGBA":
            board = self.checker(preview.size)
            board.paste(preview, mask=preview)
            preview = board
        self.photo = ImageTk.PhotoImage(preview)  # keep a reference, or Tk shows nothing
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")

    # ---------- saving

    def file_name(self, extension):
        scene, classes, seed, _, _ = self.heads_key
        return f"{scene}_{'-'.join(classes)}_{seed}.{extension}"

    def save(self):
        if self.output is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], parent=self.root,
                                            initialfile=self.file_name("png"))
        if path:
            scale = int(self.scale_var.get().lstrip("×"))
            self.output.resize((self.output.width * scale, self.output.height * scale),
                               Image.Resampling.NEAREST).save(path)
            self.status.config(text=f"saved {path}")

    def save_gif(self):
        """The whole wind loop as a looping GIF (one shared palette, so colors don't flicker)."""
        if self.layout is None or not self.layout.animated:
            return
        path = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")], parent=self.root,
                                            initialfile=self.file_name("gif"))
        if not path:
            return
        scale = int(self.scale_var.get().lstrip("×"))
        background = self.background()
        haze = haze_color(background, self.layout.size, self.layout.horizon)
        shots = [finish(Image.fromarray(f, "RGBA"), background, self.layout.horizon)
                 for f in frames(self.layout, self.bank, haze)]
        save_gif(shots, path, scale)
        self.status.config(text=f"saved {path} ({len(shots)} frames, loops every {LOOP_SECONDS:.0f}s)")


def save_gif(shots, path, scale):
    """shots: PIL frames, RGB or RGBA (binary alpha). Transparent pixels use palette index 255."""
    transparent = shots[0].mode == "RGBA"
    rgb = [s.convert("RGB") for s in shots]
    strip = Image.fromarray(np.concatenate([np.asarray(s) for s in rgb[::4]], axis=0))  # palette from a sample
    palette = strip.quantize(colors=255 if transparent else 256, method=Image.Quantize.MEDIANCUT)
    out = []
    for shot, flat in zip(shots, rgb):
        p = flat.quantize(palette=palette, dither=Image.Dither.NONE)
        if transparent:
            idx = np.asarray(p).copy()
            idx[np.asarray(shot)[..., 3] == 0] = 255
            p = Image.fromarray(idx, "P")
            p.putpalette(palette.getpalette())
        out.append(p.resize((p.width * scale, p.height * scale), Image.Resampling.NEAREST))
    extra = dict(transparency=255, disposal=2) if transparent else {}
    out[0].save(path, save_all=True, append_images=out[1:], duration=int(1000 / FPS), loop=0, optimize=False, **extra)


def selftest():
    """python app.py --selftest: every scene, a wind loop and a GIF, without opening a window. Used by
    build_app.py on the built executable (that's how CI knows the Windows/Linux build actually runs).
    Exit code 0 = fine."""
    # A windowed Windows build has no stdout, and an uncaught exception there opens a message box that
    # would hang CI: log to a file (build_app.py prints it) and always exit with a code instead.
    log = sys.stdout if sys.stdout is not None else open(SELFTEST_LOG, "w")
    try:
        run_selftest(log)
    except Exception:
        traceback.print_exc(file=log)
        log.flush()
        sys.exit(1)
    log.flush()


def run_selftest(log):
    start = time.time()
    model = FlowerModel()
    style = dict(colors=12, outline=True, sharpness=0.6, lines=0.4, flatten=0.4)
    for scene, classes in [("single", ["rose"]), ("bouquet", ["rose", "tulip"]), ("field", CLASSES)]:
        labels = scene_labels(scene, classes)
        heads = model.heads(labels, seed=1, best_of=2)
        layout = make_layout(scene, labels, 1, horizon=FIELD_HORIZON)
        bank = SpriteBank(heads, style)
        background = "meadow" if "meadow" in PICTURES else (0, 0, 0)
        haze = haze_color(background, layout.size, layout.horizon) if layout.horizon else None
        shots = [finish(Image.fromarray(f, "RGBA"), background, layout.horizon)
                 for f in (frames(layout, bank, haze)[:6] if layout.animated else [layout.render(bank)])]
        assert shots[0].size == layout.size and np.asarray(shots[0]).std() > 5, f"{scene}: blank picture"
        print(f"{scene}: {len(heads)} heads, {len(shots)} frame(s) OK", file=log)
    with tempfile.TemporaryDirectory() as tmp:
        save_gif(shots, Path(tmp) / "wind.gif", 2)
    # The window: Tk + the theme + an image through Pillow's Tk bridge (a PyInstaller build once passed
    # everything above and then showed an empty window). Skipped only where there's no display at all.
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"window: skipped, no display ({e})", file=log)
    else:
        root.withdraw()
        sv_ttk.set_theme("dark")
        photo = ImageTk.PhotoImage(shots[0].resize((shots[0].width * 4, shots[0].height * 4), Image.Resampling.NEAREST))
        tk.Label(root, image=photo).pack()
        root.update()
        root.destroy()
        print("window: Tk, theme and image display OK", file=log)
    print(f"selftest passed in {time.time() - start:.1f}s ({model.meta['arch']}, {model.meta['size']}px)", file=log)


def main():
    if "--selftest" in sys.argv:
        return selftest()
    root = tk.Tk(className="pixel-flowers")  # window class, matched by the desktop entry's StartupWMClass
    icon = resource("assets", "icon.png")
    if icon.exists():
        root.iconphoto(True, tk.PhotoImage(file=icon))
    try:
        model = FlowerModel()
    except FileNotFoundError:
        root.withdraw()
        messagebox.showerror("Pixel Flowers", f"The model files are missing from\n{weights_dir()}\n\n"
                             "From a source checkout, run: python export_onnx.py")
        return
    PixelFlowersApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
