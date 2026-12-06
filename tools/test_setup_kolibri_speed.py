"""Tests for setup.py's Kolibri speed choice (--kolibri-speed): the run config gets the slot-decode accelerations that were
measured at 36.5 tok/s against 14.6 at 8K on the RX 7800 XT, and gets none of them when the plain path is asked for or the
placement has no pinned table to fill.  No GPU, no model, nothing installed.

    python -m unittest tools.test_setup_kolibri_speed
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

# setup.kolibri_expert_placement's two legs (setup.py): the pinned table with its residency map, and the mmap demand cache
PINNED = (["--expert-slots", "auto", "--expert-slots-hot", "--expert-slots-profile", "/x/hot.prof",
           "--vram-reserve-mib", "1024"], {}, "")
MMAP = (["--expert-no-pin", "--expert-slots", "auto", "--expert-slots-hot", "--expert-slots-profile", "/x/hot.prof",
         "--vram-reserve-mib", "1024"], {"STRATA_KOLIBRI_NOPIN_PROFILE": "demand"}, "note")


def args(**kw):
    return SimpleNamespace(kolibri_speed=kw.pop("kolibri_speed", "fast"), **kw)


class KolibriSpeed(unittest.TestCase):
    def test_the_fast_path_is_what_the_measurements_used(self):
        env, extra = setup.kolibri_decode_fast(args(), PINNED)
        self.assertEqual(env["STRATA_KOLIBRI_DEC_SLOT_REUSE_Q8"], "1")     # 14.6 -> 36.5 tok/s
        self.assertEqual(env["STRATA_KOLIBRI_DEC_ONE_QUEUE"], "1")
        self.assertEqual(env["STRATA_KOLIBRI_ATTN_MB"], "48")              # 512 hangs with the arms on this card
        self.assertEqual(env["STRATA_KOLIBRI_RES_TOP"], "56")
        self.assertEqual(env["STRATA_GEMM_DETERMINISTIC"], "1")           # the qualification's setting
        self.assertIn([" --expert-slots-swaps".strip(), "96"], extra)

    def test_the_plain_path_asks_for_nothing(self):
        """--kolibri-speed default is the unchanged-numbers setting: no arms, no extra arguments."""
        env, extra = setup.kolibri_decode_fast(args(kolibri_speed="default"), PINNED)
        self.assertEqual((env, extra), ({}, []))

    def test_the_mmap_leg_gets_nothing(self):
        """Without the pinned table the residency map has nothing to fill: the arms are not written."""
        env, extra = setup.kolibri_decode_fast(args(), MMAP)
        self.assertEqual((env, extra), ({}, []))

    def test_no_placement_means_nothing(self):
        """A family without a placement decision of its own (the `else` branch in setup) gets nothing."""
        self.assertEqual(setup.kolibri_decode_fast(args(), None), ({}, []))

    def test_the_setup_flag_exists_with_both_choices(self):
        """`--kolibri-speed` must be a real option: the person can turn the arms off without editing the config."""
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn('"--kolibri-speed", choices=["fast", "default"]', src)
        self.assertIn("docs/KOLIBRI_SPEED.md", src)


if __name__ == "__main__":
    unittest.main()
