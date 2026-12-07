"""Choose the video areas of the current iVMS‑4200 layout."""

import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from ivms import IvmsCamera, valid_regions
from screen_theme import BACKGROUND, CANVAS, NAME


class IvmsPicker:
    def __init__(self, app, window, saved=None):
        self.app, self.source = app, window
        self.rectangles = []
        self.actual = self.start = self.photo = None
        self.frame = None
        self.saved = saved
        self.camera = IvmsCamera(window.title, window=window)
        self.window = tk.Toplevel(app.root, bg=BACKGROUND)
        self.window.title(f"{NAME} · камеры iVMS‑4200")
        self.window.geometry("960x690")
        self.window.minsize(590, 420)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.hint = tk.StringVar(value="Откройте Main View в iVMS‑4200 и выведите нужные камеры.")
        app.label(self.window, textvariable=self.hint, wraplength=830, justify="left").pack(anchor="w", padx=12, pady=9)
        self.canvas = tk.Canvas(self.window, bg=CANVAS, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=12)
        self.canvas.bind("<Configure>", lambda _: self.paint())
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        actions = ttk.Frame(self.window)
        actions.pack(fill="x", padx=12, pady=9)
        ttk.Button(actions, text="Отменить область", command=self.undo).pack(side="left")
        ttk.Button(actions, text="Обновить кадр", command=self.refresh).pack(side="left", padx=6)
        self.save = ttk.Button(actions, text="Сохранить и запустить", command=self.confirm, state="disabled")
        self.save.pack(side="right")
        self.timer = self.window.after(80, self.poll)

    def poll(self):
        if self.frame is None and self.camera.latest is not None:
            self.frame = self.camera.latest
            if self.saved and self.saved.get("size") == list(self.frame.shape[1::-1]):
                old = self.saved.get("regions")
                if valid_regions(old):
                    self.rectangles = list(old)
            self.saved = None
            self.paint()
        self.timer = self.window.after(120, self.poll)

    def refresh(self):
        self.frame = None
        self.rectangles.clear()
        self.actual = None
        self.paint()

    def paint(self):
        self.canvas.delete("all")
        if self.frame is None:
            self.save.configure(state="disabled")
            return
        h, w = self.frame.shape[:2]
        scale = min(self.canvas.winfo_width()/w, self.canvas.winfo_height()/h)
        fw, fh = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (self.canvas.winfo_width()-fw)//2, (self.canvas.winfo_height()-fh)//2
        self.actual = x, y, fw, fh
        display = cv2.cvtColor(cv2.resize(self.frame, (fw, fh)), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(display))
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        for i, (l, t, r, b) in enumerate(self.rectangles, 1):
            self.canvas.create_rectangle(x+l*fw, y+t*fh, x+r*fw, y+b*fh, outline="#76e1cb", width=2)
            self.canvas.create_text(x+l*fw+12, y+t*fh+10, text=str(i), fill="#76e1cb")
        self.hint.set(f"Обведите каждую нужную видеоплитку. Выбрано {len(self.rectangles)} из 16.")
        self.save.configure(state="normal" if self.rectangles else "disabled")

    def begin(self, event):
        if self.actual is not None and len(self.rectangles) < 16:
            self.start = event.x, event.y

    def draw(self, event):
        if self.start:
            self.canvas.delete("selection")
            self.canvas.create_rectangle(*self.start, event.x, event.y, outline="#ffd786", tags="selection")

    def finish(self, event):
        if self.start is None or self.actual is None:
            return
        ax, ay = self.start
        self.start = None
        x, y, w, h = self.actual
        sides = ((min(ax, event.x)-x)/w, (min(ay, event.y)-y)/h,
                 (max(ax, event.x)-x)/w, (max(ay, event.y)-y)/h)
        rect = [max(0., min(1., value)) for value in sides]
        if valid_regions([rect]):
            self.rectangles.append(rect)
        self.paint()

    def undo(self):
        if self.rectangles:
            self.rectangles.pop()
        self.paint()

    def confirm(self):
        if self.frame is None or not valid_regions(self.rectangles):
            return
        view = {"title": self.source.title, "size": list(self.frame.shape[1::-1]),
                "regions": list(self.rectangles)}
        self.close()
        self.app.store_setting("ivms_view", view)
        self.app.store_setting("camera", {"type": "ivms"})
        self.app.start_ivms(view)

    def close(self):
        self.camera.stop.set()
        self.window.after_cancel(self.timer)
        self.window.destroy()
