"""Local file picker for the same search as 'locate'. Tk is optional."""
from datetime import datetime
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import sys
from threading import Thread
import webbrowser

from .example import example_inputs
from .intake import _utc, locate_recording


def filename_time(path):
    """Only suggest times with an explicit zone. A file's modification time is unreliable."""
    match = re.search(r"(\d{4}-\d\d-\d\d)[ T](\d\d)[:-](\d\d)[:-](\d\d(?:\.\d+)?)(Z|[+-]\d\d:?\d\d)",
                      Path(path).name)
    if match:
        day, hour, minute, second, zone = match.groups()
        value = f"{day}T{hour}:{minute}:{second}{zone}"
        try:
            _utc(value)
        except ValueError:
            return ""
        return value
    return ""


def recording_options(values):
    """Validate a form before making a directory or sending any request."""
    def recording(which):
        path = Path(values[which].strip().strip('"')).expanduser()
        if not path.is_file():
            raise ValueError("Choose a local audio or video file for each recording.")
        text = values[which + "_time"].strip()
        if not text:
            raise ValueError("Enter the start time of each recording, including the time zone.")
        return path, _utc(text, "Recording start").isoformat()

    audio, start = recording("first")
    options = dict(audio=audio, start_utc=start, tracks=None, save_tracks=True)
    if values["second"].strip() or values["second_time"].strip():
        later, second_start = recording("second")
        if later.samefile(audio):
            raise ValueError("Choose two different clips, or clear the second row for a continuous recording.")
        if _utc(second_start) <= _utc(start):
            raise ValueError("Put the earlier recording first.")
        options.update(second_audio=later, second_start_utc=second_start)

    try:
        lat, lon = map(float, values["center"].replace(",", " ").split())
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError
    except ValueError:
        raise ValueError("Enter latitude, longitude in decimal degrees. For example 37.69, -121.82.") from None
    height = values["height"].strip().lower()
    if height != "auto":
        try:
            height = float(height)
            if not math.isfinite(height):
                raise ValueError
        except ValueError:
            raise ValueError("Enter auto or a height in metres above the WGS84 ellipsoid.") from None
    return dict(options, area_center=(lat, lon, height), weather="auto" if values["weather"] else None)


def analyze(values, output, progress):
    """Use the regular pipeline. Only the published example has a comparison point."""
    if values is None:
        progress("Downloading and checking two published recordings from Zenodo…")
        options = example_inputs(output, showcase=True)
        output = output / "result"
    else:
        options = recording_options(values)
    result = locate_recording(**options, output=output, workers=min(4, os.cpu_count() or 1), progress=progress)
    if result["status"] == "supported_under_model":
        lat, lon = result["estimated_lat_lon"]
        message = f"Estimated position    {lat:.5f}, {lon:.5f}    ·    Check the evidence on the map."
    else:
        reasons = result["abstention_reasons"]
        message = "No verified location. " + (result.get("guidance") or (reasons[0] if reasons else "See report."))
    return message, output / "result-map.html"


def _worker(values, output, messages):
    # Tk widgets and variables must stay on the main thread.
    try:
        message, path = analyze(values, output, lambda text: messages.put(("progress", text, None)))
    except Exception as error:
        messages.put(("error", str(error) or type(error).__name__, None))
    else:
        messages.put(("done", message, path))


class Window:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        root.title("Aircraft Doppler")
        root.columnconfigure(0, weight=1)
        self.root = root
        self.messages = Queue()
        self.path = None
        self.values = {name: tk.StringVar(root) for name in
                       ("first", "first_time", "second", "second_time", "center", "height")}
        self.values["height"].set("auto")
        self.values["weather"] = tk.BooleanVar(root)
        self.status = tk.StringVar(root, "Ready. Results are saved in Aircraft Doppler in your home folder.")
        form = ttk.Frame(root, padding=20)
        form.grid(sticky="nsew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Locate a recording", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(form, text="Use one stationary recording with two distinct flyovers, or two clips from the same spot.").grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(3, 14))

        def field(row, label, key):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12))
            item = ttk.Entry(form, width=35, textvariable=self.values[key])
            item.grid(row=row, column=1, sticky="ew", pady=3)
            return item

        for index, key in enumerate(("first", "second")):
            row = 2 + index * 2
            field(row, "Recording" if not index else "Second (optional)", key)
            ttk.Button(form, text="Browse…", command=lambda k=key: self.choose(k)).grid(
                row=row, column=2, padx=(8, 0))
            field(row+1, "Start time", key + "_time")
        ttk.Button(form, text="Clear", width=6, command=self.clear_second).grid(row=4, column=3, padx=(5, 0))
        ttk.Label(form, text="Include the time zone, e.g. 2026-05-16 16:38:18Z or 2026-05-17 02:38:18+10:00.").grid(
            row=6, column=0, columnspan=4, sticky="w", pady=(5, 14))
        field(7, "Area center", "center")
        ttk.Label(form, text="Lat, lon in degrees").grid(row=7, column=2, columnspan=2, sticky="w", padx=8)
        field(8, "Height", "height")
        ttk.Label(form, text="auto or WGS84 m").grid(row=8, column=2, columnspan=2, sticky="w", padx=8)
        ttk.Checkbutton(form, text="Include historical wind and temperature", variable=self.values["weather"]).grid(
            row=9, column=1, columnspan=3, sticky="w", pady=5)
        ttk.Label(form, wraplength=570, justify="left", text=(
            "Searches a 10 km square and ±80 seconds. Audio stays local. Flight history uses the region and time. "
            "Auto height and weather send rounded locations to Open-Meteo for noncommercial use.")).grid(
                row=10, column=0, columnspan=4, sticky="w", pady=(5, 14))

        buttons = ttk.Frame(form)
        buttons.grid(row=11, column=0, columnspan=4, sticky="ew")
        buttons.columnconfigure(2, weight=1)
        self.start = ttk.Button(buttons, text="Analyze recording", command=self.run)
        self.start.grid(row=0, column=0, padx=(0, 8))
        self.demo = ttk.Button(buttons, text="Try the example", command=lambda: self.run(example=True))
        self.demo.grid(row=0, column=1)
        self.report = ttk.Button(buttons, text="Open report", command=self.open_report, state="disabled")
        self.report.grid(row=0, column=3)
        self.bar = ttk.Progressbar(form, mode="indeterminate")
        self.bar.grid(row=12, column=0, columnspan=4, sticky="ew", pady=(14, 6))
        ttk.Label(form, textvariable=self.status, wraplength=570, justify="left").grid(
            row=13, column=0, columnspan=4, sticky="w")
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())

    def choose(self, key):
        from tkinter.filedialog import askopenfilename
        path = askopenfilename(parent=self.root, title="Choose a recording")
        if path:
            self.values[key].set(path)
            self.values[key + "_time"].set(filename_time(path))

    def clear_second(self):
        for key in ("second", "second_time"):
            self.values[key].set("")

    def open_report(self):
        if self.path and not webbrowser.open(self.path.as_uri()):
            self.status.set(f"Open the report manually at {self.path}")

    def run(self, example=False):
        values = None if example else {key: var.get() for key, var in self.values.items()}
        output = Path.home() / "Aircraft Doppler" / datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f")
        self.path = None
        for button in (self.start, self.demo, self.report):
            button.state(["disabled"])
        self.bar.start()
        self.status.set("Preparing the search…")
        Thread(target=_worker, args=(values, output, self.messages), daemon=True).start()
        self.root.after(100, self.poll)

    def poll(self):
        try:
            while True:
                kind, text, self.path = self.messages.get_nowait()
                self.status.set(text)
                if kind != "progress":
                    self.bar.stop()
                    for button in (self.start, self.demo):
                        button.state(["!disabled"])
                    if self.path:
                        self.report.state(["!disabled"])
                        self.open_report()
                    return
        except Empty:
            self.root.after(100, self.poll)


def main():
    try:
        import tkinter as tk
    except ImportError:
        sys.exit("The desktop app needs Tk. Install Tk for your Python or run 'aircraft-doppler locate --help'.")
    try:
        root = tk.Tk()
    except tk.TclError:
        sys.exit("No desktop display available. Run 'aircraft-doppler locate --help' in the terminal.")
    Window(root)
    root.mainloop()
    return 0
