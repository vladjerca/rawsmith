import shutil
import sys
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from rawsmith.data_prep.raw_decoder import RAW_EXTENSIONS
from rawsmith.pipeline.engine import Engine, find_raws

INBOX = Path.home() / "Pictures/AutoProcess/Inbox"
READY = Path.home() / "Pictures/AutoProcess/Ready"
ARCHIVE = Path.home() / "Pictures/AutoProcess/Archive"
QUIET_SECONDS = 20
LABEL = "dev.photo-engine.watch"


class _Touched(FileSystemEventHandler):
    def __init__(self):
        self.last_event = None

    def on_any_event(self, event):
        if Path(event.src_path).suffix.lower() in RAW_EXTENSIONS or event.is_directory:
            self.last_event = time.time()


def _sizes_stable(folder):
    first = {p: p.stat().st_size for p in find_raws(folder)}
    time.sleep(3)
    return first and first == {p: p.stat().st_size for p in find_raws(folder)}


def process_inbox(settings):
    for batch in sorted(p for p in INBOX.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not _sizes_stable(batch):
            continue
        stats = Engine(settings).run(batch, READY / batch.name)
        print(f"{batch.name}: {stats}", flush=True)
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        shutil.move(str(batch), str(ARCHIVE / f"{batch.name}-{time.strftime('%Y%m%d-%H%M%S')}"))


def watch(settings):
    for folder in (INBOX, READY, ARCHIVE):
        folder.mkdir(parents=True, exist_ok=True)
    handler = _Touched()
    observer = Observer()
    observer.schedule(handler, str(INBOX), recursive=True)
    observer.start()
    print(f"watching {INBOX}", flush=True)
    process_inbox(settings)
    try:
        while True:
            time.sleep(5)
            if handler.last_event and time.time() - handler.last_event > QUIET_SECONDS:
                handler.last_event = None
                process_inbox(settings)
    finally:
        observer.stop()
        observer.join()


def launchd_plist(profile):
    exe = Path(sys.executable).parent / "photo-auto"
    log = Path.home() / "Library/Logs/photo-engine.log"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array><string>{exe}</string><string>watch</string><string>--profile</string><string>{profile}</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"""
