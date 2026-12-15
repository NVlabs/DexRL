"""Resource ownership that preserves the error which triggered teardown."""

import logging
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol


class Closeable(Protocol):
    def close(self) -> None: ...


class ExitingApp(Protocol):
    """An app whose close may end the process with the status it is handed (Kit's SimulationApp)."""

    def close(self, *, exit_code: int = 0) -> None: ...


@contextmanager
def close_on_exit(resource: Closeable, *, name: str) -> Iterator[None]:
    """Close a resource, logging cleanup errors if the body is already failing.

    An exception from the body always propagates unchanged. When the body
    succeeds, a cleanup exception propagates normally rather than being hidden.
    """
    try:
        yield
    except BaseException:
        try:
            resource.close()
        except BaseException:
            logging.getLogger(__name__).exception("Failed to close %s", name)
        raise
    else:
        resource.close()


@contextmanager
def close_app_on_exit(app: ExitingApp) -> Iterator[None]:
    """Close the simulator app, reporting a failing body before the close can end the process.

    Kit's fast shutdown ends the process inside ``close`` with the status it is handed,
    so a failing body's traceback is printed first and the close is handed status 1;
    otherwise the run would end 0 with no trace of the error. The exception then
    propagates unchanged to an app whose close returns, which prints it a second time; if
    the report itself fails (a broken stderr), that error propagates, chained to the original.
    A close error is logged after a failing body and propagates after a succeeding one.
    """
    try:
        yield
    except BaseException:
        # Printed directly, not logged: logging may not be configured, and the report has to
        # reach stderr before the close; a broken stderr must not cost the close.
        try:
            traceback.print_exc()
            sys.stderr.flush()
        finally:
            try:
                app.close(exit_code=1)
            except BaseException:
                logging.getLogger(__name__).exception("Failed to close the simulator")
        # Reached only when the close returns; a fast shutdown has already ended the process.
        raise
    else:
        app.close()
