"""Allow `python -m fluidjet`."""

from fluidjet.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
