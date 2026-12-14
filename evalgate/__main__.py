"""Allow `python -m evalgate ...`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
