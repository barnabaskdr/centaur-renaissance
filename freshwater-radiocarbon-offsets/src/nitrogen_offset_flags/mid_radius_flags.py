"""Apply wide_baseline_flags.py's frozen wider-baseline rule unchanged at a 30 km radius, frozen in probe.md 2026-11-25.
Arguments: HAND_DIR"""

from nitrogen_offset_flags import wide_baseline_flags as flags2

if __name__ == "__main__":
    setattr(flags2, "WIDE_KM", 30)  # noqa: B010 flags2 types its frozen 100 as a Literal
    flags2.main()
