"""Drishti: video-first automatic number plate recognition."""

__version__ = "0.1.0"

import os as _os  # noqa: E402

# Cap the size OpenCV will decode (it reads this once, when cv2 is first imported): a
# small compressed file can otherwise declare an image of several gigabytes. 134 MP
# still covers any camera; set the variable yourself to change it.
_os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(1 << 27))

from .config import load_config  # noqa: E402

__all__ = ["load_config", "__version__"]


def __getattr__(name):  # lazy import keeps `import drishti` light
    if name == "Drishti":
        from .pipeline import Drishti

        return Drishti
    raise AttributeError(name)
