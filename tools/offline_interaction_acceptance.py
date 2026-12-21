"""Real packaged input, UI and world-feedback capture acceptance."""
import json
import statistics
from pathlib import Path

from verify_relocated_package import SmokeFailure


INPUT_SCRIPT = """focus 1
click_observed
capture
click 740 430
capture
click_observed
capture
down 250 465
move 1200 600
check_capture 1
capture
up 1200 600
check_capture 0
check_pause 0
capture
click 250 465
check_pause 1
capture
click 740 430
check_pause 1
capture
down 450 290
focus 0
focus 1
up 450 290
down 450 290
cancel_capture
check_capture 0
up 450 290
check_pause 1
capture
key_down 9
key_up 9
key_down 13
key_up 13
check_pause 0
capture
resize 1280 720
capture
resize 960 540
capture
restart
capture
click_observed
capture
finish
"""


def verify_interaction_captures(directory: Path) -> dict:
    report = json.loads((directory / "input-result.json").read_text(encoding="utf-8"))
    if report != {"inputFrames": 13, "pausedFramesVerified": 3}:
        raise SmokeFailure(f"Input capture sequence incomplete: {report}")
    timings = []
    numeric_text = {}
    values = [64, 65] + [66] * 9 + [63, 64]
    for frame, value in zip(range(16, 29), values):
        magic, dimensions, depth, pixels = (directory / f"frame-{frame}.ppm").read_bytes().split(b"\n", 3)
        width, height = map(int, dimensions.split())
        if magic != b"P6" or depth != b"255" or len(pixels) != width * height * 3:
            raise SmokeFailure("Invalid interaction image")
        if (width, height) != ((1280, 720) if frame == 25 else (960, 540)):
            raise SmokeFailure(f"Interaction frame {frame} did not resize")

        def rgb(x, y):
            return tuple(pixels[(y * width + x) * 3:(y * width + x) * 3 + 3])

        def close(actual, expected):
            return all(abs(a - b) < 4 for a, b in zip(actual, expected))

        # Value is live game state, represented by a labelled, pixel-exact bar.
        y = height - 44
        if not close(rgb(28 + 2 * value - 1, y), (0, 255, 0)) or close(rgb(28 + 2 * value, y), (0, 255, 0)):
            raise SmokeFailure(f"HUD value is not {value} in frame {frame}")
        digits = bytes(channel for py in range(height - 86, height - 71)
                       for px in range(100, 124) for channel in rgb(px, py))
        if value in numeric_text and numeric_text[value] != digits:
            raise SmokeFailure(f"HUD text for {value} changed across pause/resize/restart")
        numeric_text[value] = digits
        paused = 21 <= frame <= 23
        if close(rgb(width // 2 - 95, height // 2 - 45), (0, 0, 128)) != paused:
            raise SmokeFailure(f"Pause menu state is wrong in frame {frame}")
        # Feedback lives below the static UI fixture, away from its yellow icon
        # and cyan clipped bar. It is geometry projected by the actual camera.
        yellow = cyan = 0
        for py in range(200, height - 110):
            for px in range(330, width):
                r, g, b = rgb(px, py)
                yellow += r > 245 and g > 245 and b < 10
                cyan += r < 10 and g > 245 and b > 245
        expect_highlight = frame not in (17, 27)
        expect_marker = 17 <= frame <= 26
        # The opaque pause menu may cover the selected object's bounds. Check
        # them again after resume; the ground marker remains outside that menu.
        if (not paused and (yellow > 100) != expect_highlight) or (cyan > 60) != expect_marker:
            raise SmokeFailure(f"World feedback is wrong in frame {frame}: yellow={yellow}, cyan={cyan}")
        profile = json.loads((directory / f"ui-{frame}.json").read_text(encoding="utf-8"))
        if profile["drawCalls"] != 7 or profile["residentImages"] != 3:
            raise SmokeFailure(f"Interaction resources grew: {profile}")
        timings.append(profile["cpuPresentMilliseconds"])
    if len(set(numeric_text.values())) != 4:
        raise SmokeFailure("HUD numeric text did not change with the displayed value")
    result = {"anchoredHudValueUpdatesVerified": True, "selectionAndGroundMarkerVerified": True,
              "captureAndFocusCancellationVerified": True, "pausedMenuAndKeyboardResumeVerified": True,
              "resizeAndRestartVerified": True, "framesVerified": 13,
              "uiDrawCalls": 7, "residentImages": 3,
              "cpuPresentMillisecondsMedian": statistics.median(timings),
              "cpuPresentMillisecondsMax": max(timings)}
    (directory / "interaction-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
