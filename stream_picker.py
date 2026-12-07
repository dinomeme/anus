"""Edit direct camera connections on this Windows profile."""

import tkinter as tk
from tkinter import messagebox, ttk

from screen_theme import BACKGROUND, NAME
from streams import camera_entry, load_cameras, save_cameras


def edit_streams(app):
    cameras = load_cameras()
    dialog = tk.Toplevel(app.root, bg=BACKGROUND)
    dialog.title(f"{NAME} · прямые потоки")
    dialog.geometry("600x450")
    dialog.minsize(510, 410)
    dialog.transient(app.root)
    outer = ttk.Frame(dialog, padding=16)
    outer.pack(fill="both", expand=True)
    app.label(outer, "Прямые потоки", 17, bold=True).pack(anchor="w")
    app.label(outer, "Добавьте разрешённые RTSP-адреса регистратора. "
                     "Они хранятся в зашифрованном виде в профиле Windows.",
              wraplength=530, justify="left").pack(anchor="w", pady=(5, 10))
    listing = tk.Listbox(outer, height=6, exportselection=False, relief="flat", highlightthickness=1,
                         highlightbackground="#d5d5d6", selectbackground="#fbc40a", selectforeground="#070707")
    listing.pack(fill="both", expand=True)
    name, address, show = tk.StringVar(), tk.StringVar(), tk.BooleanVar()
    status = tk.StringVar()
    app.label(outer, "Название камеры").pack(anchor="w", pady=(8, 2))
    ttk.Entry(outer, textvariable=name).pack(fill="x")
    app.label(outer, "RTSP-адрес").pack(anchor="w", pady=(8, 2))
    row = ttk.Frame(outer)
    row.pack(fill="x")
    url = ttk.Entry(row, textvariable=address, show="•")
    url.pack(side="left", fill="x", expand=True)
    ttk.Checkbutton(row, text="Показать", variable=show,
                    command=lambda: url.configure(show="" if show.get() else "•")).pack(side="left", padx=6)
    app.label(outer, textvariable=status, wraplength=520).pack(anchor="w", pady=5)

    def rebuild():
        listing.delete(0, "end")
        for camera in cameras:
            listing.insert("end", camera["name"])

    def select(_=None):
        choice = listing.curselection()
        if choice:
            camera = cameras[choice[0]]
            name.set(camera["name"])
            address.set(camera["url"])

    def blank():
        listing.selection_clear(0, "end")
        name.set("")
        address.set("")

    def apply():
        choice = listing.curselection()
        try:
            if not choice and len(cameras) >= 16:
                raise ValueError("Можно подключить до 16 камер.")
            item = camera_entry(name.get(), address.get(), cameras[choice[0]]["id"] if choice else None)
        except ValueError as error:
            status.set(str(error))
            return
        if choice:
            cameras[choice[0]] = item
        else:
            cameras.append(item)
        rebuild()
        blank()
        status.set("Камера добавлена в список.")

    def remove():
        choice = listing.curselection()
        if choice and messagebox.askyesno(NAME, "Убрать эту камеру из списка подключения?", parent=dialog):
            cameras.pop(choice[0])
            rebuild()
            blank()

    def finish():
        if not cameras:
            status.set("Добавьте хотя бы одну камеру.")
            return
        if name.get().strip() or address.get().strip():
            choice = listing.curselection()
            selected = cameras[choice[0]] if choice else {}
            if selected.get("name") != name.get() or selected.get("url") != address.get():
                status.set("Сначала нажмите «Применить камеру».")
                return
        try:
            save_cameras(cameras)
        except OSError:
            status.set("Windows не удалось сохранить адреса в защищённом хранилище.")
            return
        dialog.destroy()
        app.store_setting("camera", {"type": "rtsp"})
        app.start_streams(cameras)

    listing.bind("<<ListboxSelect>>", select)
    actions = ttk.Frame(outer)
    actions.pack(fill="x")
    ttk.Button(actions, text="Новая", command=blank).pack(side="left")
    ttk.Button(actions, text="Применить камеру", command=apply).pack(side="left", padx=5)
    ttk.Button(actions, text="Убрать", command=remove).pack(side="left")
    ttk.Button(actions, text="Сохранить и открыть", style="Accent.TButton", command=finish).pack(side="right")
    rebuild()
