"""Live viewer for people, names, and recognized objects."""

import json
from dataclasses import replace
from itertools import count
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from recognition import Detector, Tracker
from object_examples import Embedder, Examples, apply_examples, crop_object
from person_memory import PeopleMemory, PersonEncoder, SessionPeople
from local_settings import atomic_write, directory
from fixed_objects import FixedObjects, merge_fixed, recognize_fixed
from industrial_people import IndustrialPeople
from screen_theme import ACCENT, BACKGROUND, CANVAS, INK, MUTED, NAME, PANEL, PERSON
from workshop_people import CameraProfiles, WorkshopPeople


class Scene:
    def __init__(self, index, numbers):
        self.tracker = Tracker(first_id=1 + index * 1_000_000)
        self.people = SessionPeople(numbers)
        self.previous = self.orientation = None
        self.learned = self.identified = float("-inf")
        self.entities = ()
        self.lesson_samples = {}
        self.fixed = {}
        self.fixed_at = float("-inf")
        self.workshop = None


def place_entities(entities, tile, tile_index):
    l, t, r, b = tile
    return tuple(replace(entity,
                         id=entity.id if entity.id > 0 else entity.id-tile_index*1000,
                         box=(l+(r-l)*entity.box[0], t+(b-t)*entity.box[1],
                              l+(r-l)*entity.box[2], t+(b-t)*entity.box[3]))
                 for entity in entities)


class FrameReader:
    def __init__(self, camera):
        self.camera = camera
        self.stop = Event()
        self.commands = SimpleQueue()
        self.entities = ()
        self.analysis = None
        self.frames_analyzed = 0
        self.detail_passes = 0
        self.industrial_passes = 0
        self.industrial_ready = False
        self.learned_cameras = 0
        self.tile_views = ()
        self.error = ""
        self.ready = False
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        tile_count = len(getattr(self.camera, "regions", ()))
        numbers = count(1)
        scenes = [Scene(index, numbers) for index in range(tile_count or 1)]
        keys = getattr(self.camera, "keys", ())
        profiles = CameraProfiles() if keys else None
        if profiles:
            for scene, key in zip(scenes, keys):
                scene.workshop = WorkshopPeople(key, profiles)
        views = [None] * tile_count
        cursor = 0
        next_detail = 0.
        next_industrial = 0.
        try:
            with Detector() as detector, Embedder() as embedder:
                industrial = IndustrialPeople() if profiles else None
                self.industrial_ready = industrial is not None and industrial.session is not None
                library = Examples()
                fixed_store = FixedObjects()
                zones = {}
                memory = PeopleMemory()
                encoder = PersonEncoder()
                examples = []
                loaded = float("-inf")
                self.ready = True
                while not self.stop.is_set() and not self.camera.stop.is_set():
                    self.read_commands(scenes, memory)
                    packet = None
                    destination = None
                    index = 0
                    if tile_count:
                        sample = self.camera.latest_sample
                        if sample is None:
                            self.entities = ()
                            self.tile_views = ()
                            self.stop.wait(.025)
                            continue
                        preview, tiles = sample
                        index = cursor
                        frame, destination = tiles[index]
                        cursor = (cursor + 1) % tile_count
                    else:
                        packet = getattr(self.camera, "latest_packet", None)
                        frame = packet[0] if packet is not None else self.camera.latest
                        preview = frame
                    now = monotonic()
                    scene = scenes[index]
                    if frame is None or frame is scene.previous:
                        if tile_count and frame is None and views[index] is not None:
                            views[index] = None
                            scene.entities = ()
                            self.tile_views = tuple(views)
                            self.entities = tuple(entity for view in scenes for entity in view.entities)
                        elif not tile_count:
                            self.entities = scene.tracker.visible(now)
                        self.stop.wait(.012)
                        continue
                    scene.previous = frame
                    h, w = frame.shape[:2]
                    layout = packet[2] if packet is not None else None
                    key = (w >= h, layout[1] if layout is not None else None)
                    if scene.orientation is not None and scene.orientation != key:
                        scene.tracker.reorient()
                    scene.orientation = key
                    threshold = .17 if scene.workshop else .24
                    detected = detector.detect(frame, now, use_pose=tile_count <= 1, person_threshold=threshold)
                    if scene.workshop:
                        details = ()
                        online = [i for i, item in enumerate(tiles) if item[0] is not None
                                  and scenes[i].workshop is not None
                                  and (i == index or item[0] is not scenes[i].previous)]
                        if (now >= next_detail and now-scene.workshop.last_scan >= 1.4
                                and index == min(online, key=lambda i: scenes[i].workshop.last_scan)):
                            details = scene.workshop.scan(detector, frame, detected, now)
                            next_detail = monotonic() + .29
                            self.detail_passes += 1
                            if (self.industrial_ready and now >= next_industrial
                                    and now - scene.workshop.last_industrial >= 5.
                                    and index == min(online, key=lambda i: scenes[i].workshop.last_industrial)):
                                checks = industrial.detect(frame)
                                self.industrial_ready = industrial.session is not None
                                scene.workshop.confirm_with_industrial(checks, now)
                                next_industrial = monotonic() + 2.
                                self.industrial_passes += int(self.industrial_ready)
                        detected = scene.workshop.combine(detected, details, now)
                        self.learned_cameras = sum(any(view.workshop.weights) for view in scenes if view.workshop)
                        profiles.flush()
                    if now - loaded > 1:
                        examples = library.read()
                        zones = fixed_store.read()
                        loaded = now
                    if examples and now - scene.learned > .43:
                        detected = apply_examples(frame, detected, examples, embedder)
                        scene.learned = now
                    descriptors = {}
                    if now - scene.identified >= .23:
                        descriptors = encoder.describe(frame, detected)
                        scene.identified = now
                    entities = scene.tracker.update(frame, detected, now, descriptors)
                    if scene.lesson_samples:
                        self.collect_lesson_samples(scene, frame, library, embedder, now)
                    scene.people.update(scene.tracker, now)
                    if descriptors:
                        memory.update(scene.tracker, now)
                    entities = scene.tracker.visible(now) + tuple(e for e in entities if e.id < 0)
                    if destination is not None:
                        if index < len(keys) and now - scene.fixed_at >= 1.2:
                            scene.fixed = recognize_fixed(frame, zones.get(keys[index], ()), entities,
                                                          embedder, scene.fixed, now)
                            scene.fixed_at = now
                        entities = merge_fixed(entities, scene.fixed)
                        views[index] = (frame, entities, destination)
                        self.tile_views = tuple(views)
                        scene.entities = place_entities(entities, destination, index)
                        entities = tuple(entity for view in scenes for entity in view.entities)
                    self.entities = entities
                    self.analysis = preview, entities
                    self.frames_analyzed += 1
                    if layout is not None and hasattr(self.camera, "publish_entities"):
                        self.camera.publish_entities(layout, self.entities)
        except Exception as error:
            self.error = f"Распознавание остановилось: {error}"
        finally:
            if profiles:
                profiles.flush(force=True)
            self.stop.set()

    def read_commands(self, scenes, memory):
        commands = getattr(self.camera, "actions", None)
        for queue in (self.commands, commands):
            if queue is None:
                continue
            while True:
                try:
                    action = queue.get_nowait()
                except Empty:
                    break
                if action[0] not in ("name", "lesson"):
                    continue
                scene = next((scene for scene in scenes if action[1] in scene.tracker.tracks), None)
                if scene is None:
                    continue
                if action[0] == "lesson":
                    now = monotonic()
                    scene.lesson_samples[action[1]] = (action[2], action[3], now + 2, now + 12, 0)
                    continue
                old_name, track = scene.tracker.rename(action[1], action[2])
                if track is not None and not track.name and old_name:
                    memory.forget(old_name)
                elif (track is not None and track.save_name and track.feature is not None
                      and not track.uncertain and monotonic() - track.feature_stamp < 1.5):
                    memory.save(track.name, track.feature)
                    track.save_name = False

    def collect_lesson_samples(self, scene, frame, library, embedder, now):
        people = [track.box for track in scene.tracker.tracks.values()
                  if track.label == "person" and now - track.stamp < .55]
        for number, (label, reference, due, deadline, added) in list(scene.lesson_samples.items()):
            track = scene.tracker.tracks.get(number)
            if track is None or now >= deadline or added >= 2:
                del scene.lesson_samples[number]
                continue
            if now < due or now - track.stamp > .20:
                continue
            try:
                crop = crop_object(frame, track.box, people)
                vector = embedder.features(crop)
                score = float(reference @ vector)
                if .91 <= score < .985:
                    library.add(label, vector)
                    added += 1
            except ValueError:
                pass
            scene.lesson_samples[number] = label, reference, now + 2, deadline, added


class FrameWindow:
    def __init__(self, app, camera_factory, phone=False, source_title=None):
        self.app, self.camera_factory = app, camera_factory
        self.phone = phone
        self.source_title = source_title
        self.camera = self.reader = None
        self.frame = self.photo = self.actual = None
        self.rows = {}
        self.entities = ()
        self.selected = None
        self.teaching = False
        self.drag_start = None
        self.lesson = None
        self.lesson_entity = None
        self.lesson_zone = None
        self.focus_index = None
        self.fixed_mode = tk.BooleanVar(value=False)
        self.lessons = SimpleQueue()
        self.lesson_busy = False
        self.next_phone_status = 0.
        self.window = tk.Toplevel(app.root, bg=BACKGROUND)
        self.window.title(NAME)
        self.window.geometry("1260x760")
        self.window.minsize(790, 525)
        self.window.transient(app.root)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.status = tk.StringVar(value="Подключаю камеру")
        self.counts = tk.StringVar(value="Люди 0  ·  Объекты 0")
        self.filter = tk.StringVar(value="all")
        self.draft = tk.StringVar()
        self.lesson_status = tk.StringVar()
        self.layout()
        self.timer = self.window.after(25, self.poll)
        self.start_deadline = monotonic() + 9
        self.start_timer = self.window.after(100, self.start_camera)

    def layout(self):
        header = tk.Frame(self.window, bg=BACKGROUND)
        header.pack(fill="x", padx=18, pady=(14, 10))
        self.app.label(header, self.source_title or ("Камера телефона" if self.phone else "Камера ноутбука"),
                       19, bold=True).pack(side="left")
        self.app.label(header, textvariable=self.status, color=MUTED).pack(side="right")
        nav = self.navigator = ttk.Frame(self.window)
        ttk.Button(nav, text="Все камеры", command=lambda: self.focus_camera(None)).pack(side="left")
        self.camera_menu = ttk.Combobox(nav, state="readonly", width=27)
        self.camera_menu.pack(side="left", padx=8)
        self.camera_menu.bind("<<ComboboxSelected>>", lambda _: self.focus_camera(self.camera_menu.current()))
        self.fixed_check = ttk.Checkbutton(nav, text="Предмет на постоянном месте", variable=self.fixed_mode,
                                          state="disabled")
        self.fixed_check.pack(side="left", padx=6)
        footer = tk.Frame(self.window, bg=BACKGROUND)
        footer.pack(side="bottom", fill="x", padx=18, pady=12)
        self.action = ttk.Button(footer, text="Включить камеру", command=self.toggle)
        self.action.pack(side="left")
        self.app.label(footer, textvariable=self.counts, color=MUTED).pack(side="right")
        body = tk.Frame(self.window, bg=BACKGROUND)
        body.pack(fill="both", expand=True, padx=18)
        side = tk.Frame(body, bg=BACKGROUND, width=310)
        side.pack(side="right", fill="y", padx=(14, 0))
        side.pack_propagate(False)
        self.app.label(side, "В кадре", 15, bold=True).pack(anchor="w")
        filter_row = tk.Frame(side, bg=BACKGROUND)
        filter_row.pack(fill="x", pady=6)
        for key, title in (("all", "Все"), ("people", "Люди"), ("items", "Объекты")):
            ttk.Radiobutton(filter_row, text=title, variable=self.filter, value=key).pack(side="left")
        self.list = ttk.Treeview(side, columns=("kind",), show="tree headings", selectmode="browse", height=4)
        self.list.heading("#0", text="Название")
        self.list.heading("kind", text="Тип")
        self.list.column("#0", width=173, minwidth=100)
        self.list.column("kind", width=82, minwidth=70, stretch=False)
        self.list.tag_configure("person", foreground="#236a32")
        self.list.tag_configure("item", foreground=INK)
        self.list.pack(fill="both", expand=True)
        self.list.bind("<<TreeviewSelect>>", self.choose_row)
        self.list.bind("<Button-3>", self.annotation_menu)
        self.app.label(side, "Имя человека", color=MUTED).pack(anchor="w", pady=(10, 3))
        name = tk.Frame(side, bg=BACKGROUND)
        name.pack(fill="x", pady=(0, 5))
        self.entry = ttk.Entry(name, textvariable=self.draft)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self.apply_name)
        self.rename = ttk.Button(name, text="Запомнить", command=self.apply_name, state="disabled")
        self.rename.pack(side="right", padx=(6, 0))
        self.app.label(side, "Выберите человека и введите имя.",
                       color=MUTED, wraplength=270, justify="left").pack(anchor="w")
        opts = tk.Frame(side, bg=BACKGROUND)
        opts.pack(fill="x", pady=(11, 0))
        self.draw = ttk.Button(opts, text="Выделить", command=self.begin_lesson)
        self.draw.pack(side="left")
        self.teach = ttk.Button(opts, text="Запомнить предмет", command=self.save_lesson, state="disabled")
        self.teach.pack(side="right")
        self.app.label(side, textvariable=self.lesson_status, wraplength=280, anchor="w",
                       justify="left", color=MUTED).pack(fill="x", pady=(4, 0))
        self.canvas = tk.Canvas(body, bg=CANVAS, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.paint_frame())
        self.canvas.bind("<ButtonPress-1>", self.pointer_down)
        self.canvas.bind("<B1-Motion>", self.pointer_move)
        self.canvas.bind("<ButtonRelease-1>", self.pointer_up)
        self.canvas.bind("<Double-Button-1>", self.open_tile)
        self.paint_frame()

    def start_camera(self):
        self.start_timer = None
        if self.camera is not None:
            return
        if self.app.camera is not None and self.app.camera.worker.is_alive() and monotonic() < self.start_deadline:
            self.status.set("Переключаю источник видео…")
            self.start_timer = self.window.after(150, self.start_camera)
            return
        self.toggle()

    def toggle(self):
        if self.camera is not None and not self.camera.stop.is_set():
            self.stop_camera()
            return
        for item in (self.camera, self.reader, self.app.camera):
            if item is not None and item.worker.is_alive():
                self.status.set("Камера освобождается. Повторите запуск.")
                return
        self.camera = self.camera_factory(int(self.app.camera_index.get()))
        self.reader = FrameReader(self.camera)
        names = getattr(self.camera, "names", ())
        if names:
            self.camera_menu.configure(values=names)
            self.navigator.pack(fill="x", padx=18, pady=(0,10), after=self.window.winfo_children()[0])
            saved = self.app.settings.get("viewer_focus")
            keys = self.camera.keys
            self.focus_camera(keys.index(saved) if saved in keys else None, save=False)
        self.selected = None
        self.rename.configure(state="disabled")
        self.lesson = None
        self.teach.configure(state="disabled")
        self.status.set("Подключаю камеру")
        self.action.configure(text="Остановить камеру")

    def stop_camera(self):
        if self.camera is not None:
            self.camera.stop.set()
            self.reader.stop.set()
            self.record_phone_status(force=True)
        self.rename.configure(state="disabled")
        self.status.set("Последний кадр · камера остановлена" if self.frame is not None else "Камера выключена")
        self.action.configure(text="Включить камеру")
        self.paint_frame()
        self.refresh_rows()

    def close(self):
        if self.start_timer is not None:
            self.window.after_cancel(self.start_timer)
        self.window.after_cancel(self.timer)
        self.stop_camera()
        if self.reader is not None:
            self.reader.worker.join(timeout=.5)
        self.app.camera = self.camera
        self.app.live_window = None
        self.window.destroy()

    def poll(self):
        while not self.lessons.empty():
            status = self.lessons.get_nowait()
            self.lesson_busy = False
            self.teach.configure(state="normal")
            self.lesson_status.set(status)
        if self.camera is not None and not self.camera.stop.is_set():
            if self.camera.failed:
                reason = getattr(self.camera, "reason", "") or "Не удалось получить видео"
                self.stop_camera()
                self.status.set(reason)
            else:
                raw, entities = self.current_view()
                if raw is not None and raw is not self.frame and self.drag_start is None:
                    self.frame = raw
                    self.paint_frame()
                self.entities = entities
                self.refresh_rows()
                self.paint_boxes()
                if self.reader.error:
                    reason = self.reader.error
                    self.stop_camera()
                    self.status.set(reason)
                elif getattr(self.camera, "reconnecting", False):
                    self.status.set(getattr(self.camera, "reason", "") or "Переподключаю камеру…")
                elif self.frame is None or not self.reader.ready:
                    self.status.set("Подключаю камеру и распознавание")
                else:
                    self.status.set("YOLO26n · локальное распознавание")
        else:
            self.refresh_rows()
            self.paint_boxes()
        self.record_phone_status()
        self.timer = self.window.after(33, self.poll)

    def record_phone_status(self, force=False):
        camera = self.camera
        if camera is None or not hasattr(camera, "frames_received"):
            return
        now = monotonic()
        if not force and (camera.stop.is_set() or now < self.next_phone_status):
            return
        self.next_phone_status = now + 1
        status = {"running": not camera.stop.is_set(), "received": camera.frames_received,
                  "analyzed": self.reader.frames_analyzed, "network_error": camera.last_error,
                  "detail_passes": self.reader.detail_passes,
                  "industrial_passes": self.reader.industrial_passes,
                  "industrial_ready": self.reader.industrial_ready,
                  "learned_cameras": self.reader.learned_cameras,
                  "last_frame_age_ms": round(1000 * (now - camera.last_frame_at))
                   if camera.last_frame_at is not None else None,
                  "reconnecting": camera.reconnecting, "yolo_ready": self.reader.ready,
                  "recognition_failed": bool(self.reader.error),
                  "people": sum(entity.person for entity in self.entities),
                  "items": sum(not entity.person for entity in self.entities)}
        try:
            atomic_write(directory() / "ivms-status.json", json.dumps(status).encode())
        except OSError:
            pass

    def current_view(self):
        if self.focus_index is None:
            return self.camera.latest, self.reader.entities
        sample = getattr(self.camera, "latest_sample", None)
        tiles = self.reader.tile_views
        index = self.focus_index
        if sample is not None:
            raw = sample[1][index][0]
            if raw is not None:
                return raw, tiles[index][1] if index < len(tiles) and tiles[index] is not None else ()
        return None, ()

    def focus_camera(self, index, save=True):
        self.focus_index = index
        keys = getattr(self.camera, "keys", ())
        if index is None:
            self.camera_menu.set("")
            self.fixed_mode.set(False)
        else:
            self.camera_menu.current(index)
        self.fixed_check.configure(state="normal" if index is not None else "disabled")
        if save:
            self.app.store_setting("viewer_focus", keys[index] if index is not None else None)
        self.selected = self.frame = self.lesson = self.lesson_zone = None
        self.teaching = False
        self.drag_start = None
        self.entities = ()
        self.canvas.configure(cursor="")
        self.teach.configure(state="disabled")
        self.rename.configure(state="disabled")
        self.paint_frame()

    def open_tile(self, event):
        if self.teaching or self.focus_index is not None or self.actual is None or self.camera is None:
            return
        sample = getattr(self.camera, "latest_sample", None)
        if sample is None:
            return
        x, y, w, h = self.actual
        px, py = (event.x-x)/w, (event.y-y)/h
        for index, (_, (l, t, r, b)) in enumerate(sample[1]):
            if l <= px <= r and t <= py <= b:
                self.focus_camera(index)
                break

    def lesson_view(self):
        if self.reader is None:
            return None
        if self.focus_index is None:
            return self.reader.analysis
        views = self.reader.tile_views
        index = self.focus_index
        return views[index][:2] if index < len(views) and views[index] is not None else None

    def shown(self):
        mode = self.filter.get()
        return [entity for entity in self.entities
                if mode == "all" or entity.person == (mode == "people")]

    def refresh_rows(self):
        people = sum(entity.person for entity in self.entities)
        self.counts.set(f"Люди {people}  ·  Объекты {len(self.entities)-people}")
        desired = {entity.id: (entity.label, entity.person) for entity in self.shown()}
        for number in self.rows.keys() - desired.keys():
            self.list.delete(str(number))
        for number, (label, person) in desired.items():
            if self.rows.get(number) == (label, person):
                continue
            kind = "Человек" if person else "Объект"
            tag = "person" if person else "item"
            if number not in self.rows:
                self.list.insert("", "end", iid=str(number), text=label, values=(kind,), tags=(tag,))
            else:
                self.list.item(str(number), text=label, values=(kind,), tags=(tag,))
        self.rows = desired

    def choose_row(self, _):
        selected = self.list.selection()
        if selected:
            self.select(int(selected[0]))

    def annotation_menu(self, event):
        row = self.list.identify_row(event.y)
        if self.focus_index is None or not row:
            return
        item = next((entity for entity in self.entities if str(entity.id) == row and entity.fixed is not None), None)
        if item is None:
            return
        camera = self.camera.keys[self.focus_index]
        menu = tk.Menu(self.list, tearoff=False)

        def remove():
            if messagebox.askyesno(NAME, f"Удалить метку «{item.label}»?", parent=self.window):
                FixedObjects().remove(camera, item.fixed)
                self.selected = None
                self.lesson = None
                self.teach.configure(state="disabled")

        menu.add_command(label="Удалить метку", command=remove)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def select(self, number):
        if number == self.selected:
            return
        self.selected = number
        if not self.lesson_busy:
            self.lesson = None
            self.teach.configure(state="disabled")
            self.lesson_status.set("")
        entity = next((e for e in self.entities if e.id == number), None)
        can_name = bool(entity and entity.person and number > 0)
        initial = entity.label if can_name and entity.named else ""
        self.draft.set(initial)
        self.rename.configure(state="normal" if can_name else "disabled")
        if entity is not None and not entity.person and self.frame is not None:
            analysis = self.lesson_view()
            if analysis:
                image, entities = analysis
                aligned = next((item for item in entities if item.id == number and not item.person), None)
                if aligned is not None:
                    self.set_lesson(aligned.box, image, entities, aligned.id, aligned.fixed)
            else:
                self.set_lesson(entity.box)
        if self.list.exists(str(number)) and self.list.selection() != (str(number),):
            self.list.selection_set(str(number))

    def apply_name(self, _=None):
        if self.reader is not None and not self.reader.stop.is_set() and self.selected is not None and self.selected > 0:
            self.reader.commands.put(("name", self.selected, self.draft.get()))

    def begin_lesson(self):
        if self.frame is None:
            self.lesson_status.set("Сначала покажите предмет камере.")
            return
        self.teaching = True
        self.lesson_status.set("Обведите предмет рамкой на видео.")
        self.canvas.configure(cursor="crosshair")

    def pointer_down(self, event):
        if self.teaching and self.actual is not None:
            self.drag_start = event.x, event.y
        else:
            self.choose_box(event)

    def pointer_move(self, event):
        if self.drag_start is None:
            return
        self.canvas.delete("lesson")
        self.canvas.create_rectangle(*self.drag_start, event.x, event.y,
                                     outline="#ffd786", width=2, tags="lesson")

    def pointer_up(self, event):
        if self.drag_start is None or self.actual is None:
            return
        ax, ay = self.drag_start
        x, y, w, h = self.actual
        self.drag_start = None
        self.teaching = False
        self.canvas.delete("lesson")
        self.canvas.configure(cursor="")
        box = ((min(ax,event.x)-x)/w, (min(ay,event.y)-y)/h,
               (max(ax,event.x)-x)/w, (max(ay,event.y)-y)/h)
        self.set_lesson(box)

    def set_lesson(self, box, frame=None, entities=None, entity_id=None, zone=None):
        self.lesson = None
        self.lesson_entity = None
        self.lesson_zone = None
        self.teach.configure(state="disabled")
        people = [entity.box for entity in (self.entities if entities is None else entities) if entity.person]
        try:
            self.lesson = crop_object(self.frame if frame is None else frame, box, people)
        except ValueError as error:
            self.lesson_status.set(str(error))
            return
        self.lesson_entity = entity_id
        if self.focus_index is not None and (self.fixed_mode.get() or zone is not None):
            self.lesson_zone = self.camera.keys[self.focus_index], box, zone
        if not self.lesson_busy:
            self.teach.configure(state="normal")
        self.lesson_status.set("Область выбрана. Укажите название предмета.")

    def save_lesson(self):
        if self.lesson is None or self.lesson_busy:
            return
        initial = next((entity.label for entity in self.entities if entity.id == self.lesson_entity), "")
        name = simpledialog.askstring("Запомнить предмет", "Как назвать этот предмет?",
                                      initialvalue=initial, parent=self.window)
        label = " ".join((name or "").split())[:45]
        if not label:
            return
        example, zone = self.lesson, self.lesson_zone
        reader, entity_id = self.reader, self.lesson_entity
        self.lesson_busy = True
        self.teach.configure(state="disabled")
        self.lesson_status.set("Запоминаю предмет…")

        def learn():
            try:
                with Embedder() as embedder:
                    h, w = example.shape[:2]
                    margin_y, margin_x = max(1, h//16), max(1, w//16)
                    reference = embedder.features(example)
                    if zone is not None:
                        camera, box, number = zone
                        FixedObjects().save(camera, label, box, reference, number)
                    else:
                        Examples().add_all(label, [reference,
                                                  embedder.features(example[margin_y:-margin_y, margin_x:-margin_x])])
                if zone is None and reader is not None and entity_id is not None and not reader.stop.is_set():
                    reader.commands.put(("lesson", entity_id, label, reference))
                self.lessons.put(f"Запомнил «{label}»")
            except (RuntimeError, ValueError, OSError) as error:
                self.lessons.put(str(error))

        Thread(target=learn, daemon=True).start()

    def choose_box(self, event):
        if self.actual is None:
            return
        x, y, w, h = self.actual
        pos = (event.x - x) / w, (event.y - y) / h
        matches = [e for e in self.shown()
                   if e.box[0] <= pos[0] <= e.box[2] and e.box[1] <= pos[1] <= e.box[3]]
        if matches:
            entity = min(matches, key=lambda e: ((e.box[2]-e.box[0]) * (e.box[3]-e.box[1])))
            self.select(entity.id)
            if entity.person and entity.id > 0:
                self.entry.focus_set()

    def paint_frame(self):
        c = self.canvas
        width, height = c.winfo_width(), c.winfo_height()
        if width < 3 or height < 3:
            return
        if self.frame is None:
            self.actual = None
            c.delete("all")
            c.create_text(width/2, height/2, text="Ожидаю изображение с камеры",
                          fill="#eaeaeb", font=("Segoe UI", 12))
            return
        h, w = self.frame.shape[:2]
        ratio = min(width/w, height/h)
        pw, ph = max(1, round(w*ratio)), max(1, round(h*ratio))
        self.actual = (width-pw)/2, (height-ph)/2, pw, ph
        small = cv2.resize(self.frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        if c.find_withtag("frame"):
            c.coords("frame", width/2, height/2)
            c.itemconfigure("frame", image=self.photo)
        else:
            c.delete("all")
            c.create_image(width/2, height/2, image=self.photo, tags="frame")
        self.paint_boxes()

    def paint_boxes(self):
        c = self.canvas
        c.delete("entity")
        if self.actual is None:
            return
        x, y, w, h = self.actual
        for entity in self.shown():
            l, t, r, b = entity.box
            a, btm, right, low = x+l*w, y+t*h, x+r*w, y+b*h
            color = PERSON if entity.person else ACCENT
            c.create_rectangle(a, btm, right, low, outline=color,
                               width=3 if entity.id == self.selected else 2, tags="entity")
            y_text = btm-9 if btm > y+20 else btm+10
            text = c.create_text(a+6, y_text, text=entity.label, anchor="w",
                                 font=("Segoe UI Semibold", 10), fill="#0d2023", tags="entity")
            left, top, right, bottom = c.bbox(text)
            tag = c.create_rectangle(left-4, top-1, right+4, bottom+1, fill=color, width=0, tags="entity")
            c.tag_lower(tag, text)
