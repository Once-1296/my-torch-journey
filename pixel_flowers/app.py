"""Pixel Flowers: generate a flower, a bouquet or a field, tweak the pixel-art look, save.

    python app.py

Keys: Space = new seed, Left/Right = previous/next seed, Ctrl+S = save.

Generation (the GAN + judge) runs in a worker thread so the window never freezes; style changes
(colors, outline, background...) only re-compose the flowers already generated, so they're instant.
"""
import queue
import random
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, ttk

import sv_ttk
import torch
from PIL import Image, ImageTk

from backgrounds import PICTURES, finish
from config import CLASSES, CHECKPOINT_PATH
from quality import FlowerJudge
from sample import load_generator
from scenes import SCENES, compose, generate_heads, scene_labels

SOLID = {"Transparent": None, "Black": (0, 0, 0), "White": (255, 255, 255)}
CUSTOM = "Custom color..."
SAVE_SCALES = [4, 8, 12, 16]


def picture_label(name):
    return name.replace("_", " ").capitalize()


class PixelFlowersApp:
    def __init__(self, root):
        self.root = root
        root.title("Pixel Flowers")
        root.minsize(900, 600)
        sv_ttk.set_theme("dark")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not CHECKPOINT_PATH.exists():
            raise SystemExit(f"No checkpoint at {CHECKPOINT_PATH}, run train.py first")
        self.gen, step = load_generator(self.device)
        self.judge = FlowerJudge(self.device)

        self.heads = None          # smooth 64px heads of the last generation, re-composed on style changes
        self.heads_key = None      # (scene, classes, seed, best_of, truncation) the heads belong to
        self.output = None         # last composed image, for saving
        self.custom_color = (250, 228, 196)
        self.results = queue.Queue()
        self.request_id = 0        # results of older requests are dropped

        self.backgrounds = list(SOLID) + [picture_label(p) for p in PICTURES] + [CUSTOM]
        self.picture_names = {picture_label(p): p for p in PICTURES}

        side = ttk.Frame(root, padding=(16, 12))
        side.pack(side=tk.LEFT, fill=tk.Y)
        self.build_sidebar(side)
        ttk.Label(side, text=f"GAN step {step} · {self.device}", foreground="gray").pack(side=tk.BOTTOM, anchor="w")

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
        root.after(50, self.poll)
        self.generate()

    # ---------- layout

    def build_sidebar(self, side):
        section = lambda text: ttk.Label(side, text=text, font=("", 10, "bold")).pack(anchor="w", pady=(12, 4))

        section("Scene")
        self.scene_var = tk.StringVar(value="single")
        row = ttk.Frame(side)
        row.pack(fill=tk.X)
        for scene in SCENES:
            ttk.Radiobutton(row, text=scene.capitalize(), variable=self.scene_var, value=scene,
                            style="Toggle.TButton", command=self.scene_changed).pack(side=tk.LEFT, expand=True, fill=tk.X)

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
        self.grid_scale = self.slider(side, "Pixel grid (single)", self.grid_var, 16, 64, self.render)
        self.slider(side, "Colors per flower", self.colors_var, 2, 32, self.render)
        self.slider(side, "Sharpness", self.sharp_var, 0.0, 2.0, self.render, digits=1)
        self.outline_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Outline", variable=self.outline_var, style="Switch.TCheckbutton",
                        command=self.render).pack(anchor="w", pady=(4, 0))

        section("Background")
        self.bg_var = tk.StringVar(value="Meadow" if "meadow" in PICTURES else "Black")
        bg = ttk.Combobox(side, textvariable=self.bg_var, values=self.backgrounds, state="readonly")
        bg.pack(fill=tk.X)
        bg.bind("<<ComboboxSelected>>", lambda _: self.background_changed())

        section("Quality")
        self.best_of_var = tk.IntVar(value=4 if self.judge.model is not None else 1)
        self.trunc_var = tk.DoubleVar(value=0.0)
        self.slider(side, "Best of N (judge picks)", self.best_of_var, 1, 16, self.generate)
        self.slider(side, "Truncation (0 = off)", self.trunc_var, 0.0, 2.0, self.generate, digits=1)

        row = ttk.Frame(side)
        row.pack(fill=tk.X, pady=(18, 0))
        self.scale_var = tk.StringVar(value="×8")
        ttk.Combobox(row, textvariable=self.scale_var, values=[f"×{s}" for s in SAVE_SCALES], width=4,
                     state="readonly").pack(side=tk.LEFT)
        ttk.Button(row, text="Save PNG", style="Accent.TButton", command=self.save).pack(
            side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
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
        scale.pack(fill=tk.X, pady=(0, 4))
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
        single = self.scene_var.get() == "single"
        self.grid_scale.state(["!disabled"] if single else ["disabled"])
        if single and len(self.classes()) > 1:
            first = self.classes()[0]
            for name, var in self.class_vars.items():
                var.set(name == first)
        if generate:
            self.generate()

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

    # ---------- generation (worker thread) and rendering (main thread)

    def generate(self):
        key = (self.scene_var.get(), tuple(self.classes()), self.safe_seed(),
               int(self.best_of_var.get()), float(self.trunc_var.get()) or None)
        if key == self.heads_key:
            return self.render()
        self.request_id += 1
        self.status.config(text="generating...")
        threading.Thread(target=self.work, args=(self.request_id, key), daemon=True).start()

    def work(self, request_id, key):
        scene, classes, seed, best_of, truncation = key
        start = time.time()
        try:
            heads = generate_heads(self.gen, self.judge, scene_labels(scene, list(classes)), seed, self.device,
                                   best_of, truncation)
            self.results.put((request_id, key, heads, time.time() - start, None))
        except Exception as e:  # shown in the status bar instead of dying silently in the thread
            self.results.put((request_id, key, None, 0, e))

    def poll(self):
        try:
            while True:
                request_id, key, heads, seconds, error = self.results.get_nowait()
                if request_id != self.request_id:
                    continue
                if error is not None:
                    self.status.config(text=f"generation failed: {error}")
                    continue
                self.heads, self.heads_key = heads, key
                self.render()
                n = len(heads)
                self.status.config(text=f"{n} flower{'s' * (n > 1)} in {seconds:.2f}s · seed {key[2]}")
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def background(self):
        choice = self.bg_var.get()
        if choice == CUSTOM:
            return self.custom_color
        if choice in self.picture_names:
            return self.picture_names[choice]
        return SOLID[choice]

    def render(self):
        if self.heads is None:
            return
        scene, _, seed, _, _ = self.heads_key
        background = self.background()
        self.output = finish(compose(scene, self.heads, seed, colors=int(self.colors_var.get()),
                                     outline=self.outline_var.get(), sharpness=float(self.sharp_var.get()),
                                     grid=int(self.grid_var.get()),
                                     horizon=0.62 if isinstance(background, str) else 0.40), background)
        self.show()

    def show(self):
        """Largest whole-number zoom that fits the canvas, so every art pixel stays a crisp square."""
        if self.output is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = max(1, min(cw // self.output.width, ch // self.output.height))
        preview = self.output.resize((self.output.width * zoom, self.output.height * zoom), Image.Resampling.NEAREST)
        if preview.mode == "RGBA":  # show transparency as a checkerboard
            checker = Image.new("RGB", preview.size, (200, 200, 200))
            tile = 16
            for y in range(0, preview.height, tile):
                for x in range((y // tile) % 2 * tile, preview.width, 2 * tile):
                    checker.paste((240, 240, 240), (x, y, x + tile, y + tile))
            checker.paste(preview, mask=preview)
            preview = checker
        self.photo = ImageTk.PhotoImage(preview)  # keep a reference, or Tk shows nothing
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")

    def save(self):
        if self.output is None:
            return
        scene, classes, seed, _, _ = self.heads_key
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], parent=self.root,
                                            initialfile=f"{scene}_{'-'.join(classes)}_{seed}.png")
        if path:
            scale = int(self.scale_var.get().lstrip("×"))
            self.output.resize((self.output.width * scale, self.output.height * scale),
                               Image.Resampling.NEAREST).save(path)
            self.status.config(text=f"saved {path}")


if __name__ == "__main__":
    root = tk.Tk(className="pixel-flowers")  # window class, matched by the desktop entry's StartupWMClass
    icon = Path(__file__).resolve().parent / "assets" / "icon.png"
    if icon.exists():
        root.iconphoto(True, tk.PhotoImage(file=icon))
    PixelFlowersApp(root)
    root.mainloop()
