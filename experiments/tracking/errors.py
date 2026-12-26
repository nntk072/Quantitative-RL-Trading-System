"""Errors at optional experiment tracking boundaries."""


class TrackingError(RuntimeError):
    """The tracking request was refused or its outcome could not be verified."""
