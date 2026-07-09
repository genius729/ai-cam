from __future__ import annotations

import sys

import cv2


def probe_camera(index: int, backend: int, width: int, height: int) -> bool:
    cap = cv2.VideoCapture()
    try:
        cap.open(index, backend)
        if not cap.isOpened():
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return True
        return False
    except Exception:
        return False
    finally:
        cap.release()


def main() -> int:
    if len(sys.argv) != 5:
        return 2

    index, backend, width, height = (int(value) for value in sys.argv[1:])
    if probe_camera(index, backend, width, height):
        print("1")
        return 0

    print("0")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
