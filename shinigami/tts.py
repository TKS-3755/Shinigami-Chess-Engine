"""Optional text-to-speech (pyttsx3). Fully lazy and non-blocking."""

import logging
import threading

_engine = None
_available = None
_init_lock = threading.Lock()
_speak_lock = threading.Lock()
ENABLED = True  # set False (e.g. in UCI mode) to silence speech entirely


def _init():
    global _engine, _available
    with _init_lock:
        if _available is not None:
            return _available
        try:
            import pyttsx3
            _engine = pyttsx3.init()
            _engine.setProperty('rate', 130)
            _available = True
        except Exception:
            _engine = None
            _available = False
        return _available


def speak_text(text: str, block: bool = False):
    """Speak `text` in a background thread (never stalls the game loop)."""
    if not ENABLED or not text or not _init():
        return

    def _run():
        with _speak_lock:
            try:
                _engine.say(text)
                _engine.runAndWait()
            except Exception as e:  # pragma: no cover - audio backends vary
                logging.error(f"TTS failed to speak: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    if block:
        t.join()
