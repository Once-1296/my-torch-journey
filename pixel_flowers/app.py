"""Pixel Flowers: pick a class, generate, tweak the pixel-art look, save.

    python app.py
"""
import random
import tkinter as tk
from tkinter import colorchooser, filedialog, ttk

import torch
from PIL import Image, ImageTk

from config import CLASSES, CHECKPOINT_PATH
from pixelate import pixelate
from sample import load_generator, generate

PREVIEW = 512


class PixelFlowersApp:
    def __init__(self, root):
        self.root = root
        root.title("Pixel Flowers")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not CHECKPOINT_PATH.exists():
            raise SystemExit(f"No checkpoint at {CHECKPOINT_PATH}, run train.py first")
        self.gen, step = load_generator(self.device)

        self.flower = None    # last generated smooth image, re-pixelated when sliders move
        self.output = None    # last pixel-art image, for saving
        self.background = (0, 0, 0)

        # 1. Sidebar controls
        side = ttk.Frame(root, padding=12)
        side.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(side, text="Flower").pack(anchor="w")
        self.class_var = tk.StringVar(value=CLASSES[0])
        ttk.OptionMenu(side, self.class_var, CLASSES[0], *CLASSES, command=lambda _: self.generate()).pack(fill=tk.X)

        ttk.Label(side, text="Seed").pack(anchor="w", pady=(10, 0))
        seed_row = ttk.Frame(side)
        seed_row.pack(fill=tk.X)
        self.seed_var = tk.IntVar(value=0)
        ttk.Entry(seed_row, textvariable=self.seed_var, width=10).pack(side=tk.LEFT)
        ttk.Button(seed_row, text="Random", command=self.random_seed).pack(side=tk.LEFT, padx=4)

        ttk.Button(side, text="Generate", command=self.generate).pack(fill=tk.X, pady=10)

        self.grid_var = tk.IntVar(value=32)
        self.colors_var = tk.IntVar(value=12)
        for label, var, lo, hi in [("Pixel grid", self.grid_var, 12, 64), ("Colors", self.colors_var, 2, 32)]:
            ttk.Label(side, text=label).pack(anchor="w")
            tk.Scale(side, variable=var, from_=lo, to=hi, orient=tk.HORIZONTAL,
                     command=lambda _: self.render()).pack(fill=tk.X)

        ttk.Label(side, text="Background").pack(anchor="w", pady=(10, 0))
        self.bg_var = tk.StringVar(value="black")
        for text, value in [("Black", "black"), ("Transparent", "transparent"), ("Color...", "color")]:
            ttk.Radiobutton(side, text=text, variable=self.bg_var, value=value,
                            command=self.background_changed).pack(anchor="w")

        ttk.Button(side, text="Save PNG", command=self.save).pack(fill=tk.X, pady=(16, 0))
        ttk.Label(side, text=f"model: step {step}\n{self.device}", foreground="gray").pack(side=tk.BOTTOM, anchor="w")

        # 2. Preview
        self.canvas = tk.Canvas(root, width=PREVIEW, height=PREVIEW, highlightthickness=0)
        self.canvas.pack(side=tk.RIGHT, padx=12, pady=12)
        self.generate()

    def random_seed(self):
        self.seed_var.set(random.randint(0, 99_999))
        self.generate()

    def generate(self):
        self.flower = generate(self.gen, self.class_var.get(), 1, self.seed_var.get(), self.device)[0]
        self.render()

    def background_changed(self):
        if self.bg_var.get() == "color":
            rgb, _ = colorchooser.askcolor(color="#%02x%02x%02x" % self.background)
            if rgb:
                self.background = tuple(int(v) for v in rgb)
        self.render()

    def render(self):
        if self.flower is None:
            return
        bg = None if self.bg_var.get() == "transparent" else (
            self.background if self.bg_var.get() == "color" else (0, 0, 0))
        grid = self.grid_var.get()
        self.output = pixelate(self.flower, grid=grid, colors=self.colors_var.get(), background=bg, scale=1)

        preview = self.output.resize((PREVIEW, PREVIEW), Image.Resampling.NEAREST)
        if preview.mode == "RGBA":  # show transparency as a checkerboard
            checker = Image.new("RGB", (PREVIEW, PREVIEW), (200, 200, 200))
            tile = PREVIEW // 16
            for i in range(16):
                for j in range(16):
                    if (i + j) % 2:
                        checker.paste((240, 240, 240), (i * tile, j * tile, (i + 1) * tile, (j + 1) * tile))
            checker.paste(preview, mask=preview)
            preview = checker
        self.photo = ImageTk.PhotoImage(preview)  # keep a reference, or Tk shows nothing
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")

    def save(self):
        if self.output is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                            initialfile=f"{self.class_var.get()}_{self.seed_var.get()}.png")
        if path:
            scale = max(1, 512 // self.output.width)  # save big enough to look crisp
            self.output.resize((self.output.width * scale,) * 2, Image.Resampling.NEAREST).save(path)


if __name__ == "__main__":
    root = tk.Tk()
    PixelFlowersApp(root)
    root.mainloop()
