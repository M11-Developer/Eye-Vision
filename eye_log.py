"""Crash and error log. Everything goes to logs/eye.log (rotating, 1 MB x 3). Send that file when reporting a problem."""
import logging, logging.handlers, os, sys, threading, traceback

LOG = logging.getLogger("eye")


def setup(base):
    d = os.path.join(base, "logs"); os.makedirs(d, exist_ok=True)
    for old_h in list(LOG.handlers):
        LOG.removeHandler(old_h); old_h.close()
    h = logging.handlers.RotatingFileHandler(os.path.join(d, "eye.log"), maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s: %(message)s"))
    LOG.addHandler(h); LOG.setLevel(logging.INFO)
    LOG.info("EYE Vision Studio 1.0.0 started on %s", sys.platform)

    def crash(exc_type, exc, tb):
        LOG.critical("Unhandled error:\n%s", "".join(traceback.format_exception(exc_type, exc, tb)))
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = crash

    def thread_crash(args):
        LOG.error("Error in background thread %s:\n%s", args.thread.name if args.thread else "?",
                  "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))
    threading.excepthook = thread_crash
    return os.path.join(d, "eye.log")
