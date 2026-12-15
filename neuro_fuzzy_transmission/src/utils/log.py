"""Minimal logging setup shared by all modules."""
import logging

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring the root handler once on first use."""
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        _CONFIGURED = True
    return logging.getLogger(name)
