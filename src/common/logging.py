"""Project logging helper."""

from __future__ import annotations

import logging as _logging


def get_logger(name: str) -> _logging.Logger:
    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return _logging.getLogger(name)
