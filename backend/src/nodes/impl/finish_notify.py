"""Chain-completion sound and Windows toast notification.

Configuration lives in <storage_dir>/notify.json and is created on first use:
{
  "enabled": true,          # master switch
  "sound": "notify.wav",    # file in C:\\Windows\\Media, or an absolute path to a .wav
  "repeat": 3,              # how many times to play it
  "gap_ms": 700,            # pause between repeats
  "toast": true,            # also show a Windows notification
  "title": "chaiNNer",
  "message": "Граф выполнен",
  "success_only": true      # stay silent on failed/cancelled runs
}
Never let a notification problem fail the chain: callers wrap this in try/except.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

# Keys of the settings shown in chaiNNer's Settings dialog (chaiNNer_standard).
KEY_ENABLED = "notify_enabled"
KEY_SOUND = "notify_sound"
KEY_TOAST = "notify_toast"
KEY_REPEAT = "notify_repeat"

DEFAULTS = {
    "enabled": True,
    "sound": "notify.wav",
    "repeat": 3,
    "gap_ms": 700,
    "toast": True,
    "title": "chaiNNer",
    "message": "Граф выполнен",
    "success_only": True,
}


def config_path(storage_dir: Path) -> Path:
    return storage_dir / "notify.json"


def available_sounds() -> list[dict]:
    """Dropdown options for the Settings dialog: system WAVs plus a plain beep."""
    options = [{"label": "System beep", "value": ""}]
    if os.name == "nt":
        media = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Media"
        options.extend(
            {"label": path.stem, "value": path.name}
            for path in sorted(media.glob("*.wav"), key=lambda p: p.name.lower())
        )
    return options


def load_config(storage_dir: Path) -> dict:
    path = config_path(storage_dir)
    config = dict(DEFAULTS)
    if not path.is_file():
        try:
            storage_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            return config
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            config.update({key: stored[key] for key in DEFAULTS if key in stored})
    except (OSError, ValueError):
        pass
    return config


def resolve_sound(value: object) -> str | None:
    """A name from C:\\Windows\\Media, or an absolute path to a WAV file."""
    if not isinstance(value, str) or not value:
        return None
    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate) if candidate.is_file() else None
    media = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Media"
    for name in (value, value if value.lower().endswith(".wav") else value + ".wav"):
        path = media / name
        if path.is_file():
            return str(path)
    return None


def _play(wav: str | None, repeat: int, gap_ms: float) -> None:
    import winsound

    try:
        if wav is None:
            for _ in range(max(1, min(repeat, 10))):
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
                time.sleep(max(0, gap_ms) / 1000)
            return
        for index in range(max(1, min(repeat, 10))):
            winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_SYNC)
            if index + 1 < repeat:
                time.sleep(max(0, gap_ms) / 1000)
        winsound.PlaySound(None, winsound.SND_FILENAME)
    except Exception:
        pass


def _toast(title: str, message: str) -> None:
    script = Path(__file__).with_name("notify_toast.ps1")
    if not script.is_file():
        return
    command = [
        "powershell.exe",
        "-NoProfile",
        "-WindowStyle",
        "Hidden",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-Title",
        title,
        "-Message",
        message,
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=flags,
    )


def notify_chain_finished(
    storage_dir: Path, *, success: bool = True, settings: object | None = None
) -> None:
    """Play the configured sound and/or show a toast after a chain run.

    `settings` is the chaiNNer_standard SettingsParser of the run: values chosen in
    the Settings dialog win over notify.json. Safe to call from an executor's
    `finally`: all errors are swallowed.
    """
    if os.name != "nt":
        return
    config = load_config(storage_dir)
    if settings is not None:
        try:
            config["enabled"] = settings.get_bool(KEY_ENABLED, config["enabled"])
            config["sound"] = settings.get_str(KEY_SOUND, config["sound"])
            config["toast"] = settings.get_bool(KEY_TOAST, config["toast"])
            config["repeat"] = settings.get_int(KEY_REPEAT, config["repeat"])
        except Exception:
            pass
    if not config.get("enabled"):
        return
    if config.get("success_only") and not success:
        return

    wav = resolve_sound(config.get("sound"))
    try:
        repeat = int(config.get("repeat", 3))
    except (TypeError, ValueError):
        repeat = 3
    try:
        gap = float(config.get("gap_ms", 700))
    except (TypeError, ValueError):
        gap = 700
    threading.Thread(
        target=_play, args=(wav, repeat, gap), daemon=True, name="chainner-notify"
    ).start()

    if config.get("toast"):
        try:
            _toast(str(config.get("title", "chaiNNer")), str(config.get("message", "")))
        except Exception:
            pass
