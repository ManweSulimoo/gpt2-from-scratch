"""
logging_utils.py -- The log of the scripts: each message with its date, its level and its source, on the
console and in a file.

    log = logging.getLogger("train")                          # at the top of a script
    setup_logging(log.name, "runs/gpt2/train.log")            # in its main(), once the arguments are read
    log.info("step %d | loss %.4f", step, loss)

The modules of the package only call logging.getLogger(__name__); the scripts choose where the messages go,
here. The other libraries stay at WARNING: at INFO, httpx (under huggingface_hub) writes a line at every
HTTP request.
"""
import logging
from pathlib import Path

PACKAGE = __name__.split(".")[0]            # the package this module belongs to
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"           # the date too: a training run lasts days


def setup_logging(name, log_file=None, level=logging.INFO):
    """Sends the log messages to the console and, if given, to a file; returns the logger of the script.

    Args:
        name (str): name of the script's logger, shown on each of its lines (e.g. "train").
        log_file (str or Path or None): file the messages are appended to, created with its folder if needed;
            None: the console only.
        level (int): lowest level shown for the script and the package (logging.INFO, logging.DEBUG, ...);
            the other libraries show WARNING and above.

    Returns:
        logging.Logger: the logger of the script.
    """
    handlers = [logging.StreamHandler()]                          # the console (stderr)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    # force=True: a second call (a notebook, a test) replaces the configuration instead of being ignored
    logging.basicConfig(level=logging.WARNING, format=FORMAT, datefmt=DATE_FORMAT, handlers=handlers, force=True)
    logging.getLogger(PACKAGE).setLevel(level)
    log = logging.getLogger(name)
    log.setLevel(level)
    return log
