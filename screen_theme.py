"""Native controls using the Hobbyka brand palette."""

import ctypes
from pathlib import Path
from tkinter import font
from PIL import Image, ImageDraw, ImageTk

NAME = "Хоббика Скрин"
BACKGROUND = "#f5f7fa"
PANEL = "#ffffff"
INK = "#070707"
MUTED = "#575960"
BORDER = "#d5d5d6"
ACCENT = "#fbc40a"
CANVAS = "#1e1e1e"
PERSON = "#52c652"


def set_button_styles(root, style):
    add_private_font = ctypes.windll.gdi32.AddFontResourceExW
    add_private_font.argtypes = (ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p)
    for asset in (Path(__file__).with_name("assets")).glob("Inter-*.ttf"):
        add_private_font(str(asset), 0x10, None)
    family = "Inter" if "Inter" in font.families(root) else "Segoe UI"
    style.configure(".", background=BACKGROUND, foreground=INK, font=(family, 10))
    assets = []
    for name, colors in (("TButton", (PANEL, "#eaeaeb", "#d5d5d6")),
                         ("Accent.TButton", (ACCENT, "#f7a039", "#eaeaeb"))):
        normal, hover, disabled = colors
        photos = []
        for color in (normal, hover, disabled):
            image = Image.new("RGBA", (30, 30))
            ImageDraw.Draw(image).rounded_rectangle((0, 0, 29, 29), radius=9, fill=color,
                                                   outline=BORDER if name == "TButton" else color)
            photos.append(ImageTk.PhotoImage(image, master=root))
        element = "Hobbyka" + name.split(".")[0] + ".surface"
        style.element_create(element, "image", photos[0], ("disabled", photos[2]),
                             ("active", photos[1]), border=10, sticky="nsew")
        style.layout(name, [(element, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})
        ]})])
        style.configure(name, padding=(14, 8), foreground=INK, font=(family, 10, "bold"))
        style.map(name, foreground=[("disabled", "#808185")])
        assets.extend(photos)
    return family, assets
