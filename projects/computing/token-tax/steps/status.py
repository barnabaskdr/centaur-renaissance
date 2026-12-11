"""Report each step as done or pending from whether its final output file exists under `work/`."""

from pathlib import Path

from token_tax.store import WORK

STEPS = Path(__file__).resolve().parent

# The file each step writes last. A step whose directory exists without it is still pending.
FINAL = {
    "01-corpus": "manifest.sha256",
    "02-fertility": "result.parquet",
    "03-closed-count": "result.parquet",
    "04-validate": "verdict.json",
    "05-derive": "result.parquet",
    "06-output-side": "result.parquet",
    "07-render": "site/index.html",
    "08-reasoning-side": "result.parquet",
    "09-input-metrics": "meta.json",
}


def main() -> None:
    """Print one line per step directory."""
    for step in sorted(p.name for p in STEPS.iterdir() if p.is_dir() and p.name[:2].isdigit()):
        final = FINAL.get(step)
        state = "done" if final and (WORK / step / final).exists() else "pending"
        print(f"{step:<18} {state}")


if __name__ == "__main__":
    main()
