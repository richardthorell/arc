"""Feature image checks must distinguish actual color motion from moving occlusion."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_features_acceptance import verify_motion, verify_runtime_evidence
from verify_relocated_package import SmokeFailure


def rgb(coverage):
    image = bytearray([20, 20, 20] * 100)
    for name, pixels in coverage.items():
        color = bytes((180, 35, 210) if "actor" in name else (20, 190, 80))
        for pixel in pixels:
            image[pixel * 3:pixel * 3 + 3] = color
    return bytes(image)


class FeatureMotionTests(unittest.TestCase):
    def test_frozen_actor_with_moving_foreground_particle_cannot_pass(self):
        actor, particle = "Offline animated actor 0", "Offline particle 0"
        silhouette = set(range(60))
        before_particle, after_particle = set(range(20)), set(range(20, 40))
        before = {actor: silhouette - before_particle, particle: before_particle}
        after = {actor: silhouette - after_particle, particle: after_particle}
        self.assertEqual(len(before[actor] ^ after[actor]), 40)
        self.assertNotEqual(rgb(before), rgb(after))
        with self.assertRaisesRegex(SmokeFailure, "'unoccludedChangedPixels': 0"):
            verify_motion(actor, before, after, rgb(before), rgb(after), 20)

    def test_real_unoccluded_color_deformation_reports_measured_counts(self):
        actor = "Offline animated actor 0"
        before, after = {actor: set(range(20))}, {actor: set(range(20, 40))}
        result = verify_motion(actor, before, after, rgb(before), rgb(after), 20)
        self.assertEqual(result["unoccludedChangedPixels"], 40)
        self.assertEqual(result["rgbChangedPixels"], 40)

    def test_static_background_revealed_by_actor_motion_does_not_hide_evidence(self):
        actor, background = "Offline animated actor 0", "Offline floor"
        before_actor, after_actor = set(range(20)), set(range(20, 40))
        before = {actor: before_actor, background: set(range(100)) - before_actor}
        after = {actor: after_actor, background: set(range(100)) - after_actor}
        result = verify_motion(actor, before, after, rgb(before), rgb(after), 20)
        self.assertEqual(result["occludedChangedPixels"], 0)
        self.assertEqual(result["unoccludedChangedPixels"], 40)
        self.assertEqual(result["rgbChangedPixels"], 40)

    def test_object_id_motion_without_output_color_motion_is_rejected(self):
        actor = "Offline animated actor 1"
        before, after = {actor: set(range(20))}, {actor: set(range(20, 40))}
        same_image = bytes([80, 80, 80] * 100)
        with self.assertRaisesRegex(SmokeFailure, "'rgbChangedPixels': 0"):
            verify_motion(actor, before, after, same_image, same_image, 20)

    def test_moving_actor_cannot_falsely_prove_frozen_attachment_motion(self):
        attachment, actor = "Offline hand attachment", "Offline animated actor 0"
        before = {attachment: set(range(4, 8)), actor: set(range(4))}
        after = {attachment: set(range(4)), actor: set(range(4, 8))}
        with self.assertRaisesRegex(SmokeFailure, "'unoccludedChangedPixels': 0"):
            verify_motion(attachment, before, after, rgb(before), rgb(after), 4)


class FeatureLifecycleTests(unittest.TestCase):
    @staticmethod
    def evidence(worlds=14, transitions=2):
        lines = ["ARC offline particle burst 3 accepted=0 live=32",
                 "ARC offline audio decoded spatial output verified"]
        for index in range(worlds):
            events = 4 if index == worlds - 2 else 1 if index == worlds - 1 else 0
            lines.extend(("ARC offline particles installed",
                          "ARC offline particles stopped live=0 pool=0 clean=1",
                          "ARC offline animation stopped: instances=0 assets=0 released=1",
                          f"ARC offline audio stopped events={events} device=1 deviceSamples=100 samples=100 clean=1"))
        lines.extend(["ARC offline animation transitions verified: ticks=160"] * transitions)
        return "\n".join(lines)

    def test_fixed_script_requires_fourteen_worlds_and_two_transition_checks(self):
        result = verify_runtime_evidence(self.evidence())
        self.assertEqual(result["lifecycleEvidence"]["installedWorlds"], 14)
        self.assertEqual(result["lifecycleEvidence"]["animationTransitionChecks"], 2)

    def test_balanced_but_wrong_world_totals_fail(self):
        for worlds in (13, 15):
            with self.subTest(worlds=worlds), self.assertRaisesRegex(SmokeFailure, "Expected 14"):
                verify_runtime_evidence(self.evidence(worlds=worlds))

    def test_missing_or_duplicate_transition_checks_fail(self):
        for transitions in (1, 3):
            with self.subTest(transitions=transitions), self.assertRaisesRegex(SmokeFailure, "Expected 2"):
                verify_runtime_evidence(self.evidence(transitions=transitions))


if __name__ == "__main__":
    unittest.main()
