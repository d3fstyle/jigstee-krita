"""Jigstee screen-print color separation plugin for Krita 6."""


def createExtension(parent):  # noqa: N802 — Krita plugin entry point (some builds)
    from .plugin import JigsteeExtension

    return JigsteeExtension(parent)


try:
    from krita import Krita  # type: ignore

    from .plugin import JigsteeExtension

    # Same registration pattern as working pykrita plugins (e.g. krita_reveal):
    # Tools → Scripts appears when the Extension is added at import time.
    Krita.instance().addExtension(JigsteeExtension(Krita.instance()))
    print("[Jigstee] Extension registered.")
except ImportError:
    # Outside Krita (unit tests): package imports engine without LibKis.
    pass
except Exception as exc:  # noqa: BLE001 — surface load errors in Krita stdout
    import traceback

    print(f"[Jigstee] FATAL ERROR during initialization: {exc}")
    traceback.print_exc()
