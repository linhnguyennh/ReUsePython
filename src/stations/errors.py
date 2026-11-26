from enum import IntEnum


class ErrorCode(IntEnum):
    """Why a station command failed. 1-99 are shared by every station, 100+ are station-specific."""
    NOT_READY = 1
    TIMEOUT = 5
    NO_OBJECT = 6
    COMPUTE_FAILED = 100


class StationError(Exception):
    """Raised by a station command instead of returning None, so the caller knows why it failed."""

    def __init__(self, code: ErrorCode, message: str = ""):
        self.code = code
        super().__init__(f"{code.name}: {message}" if message else code.name)
