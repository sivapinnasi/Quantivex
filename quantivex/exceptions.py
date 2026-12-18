"""Custom exceptions for Quantivex."""


class QuantivexError(Exception):
    """Base exception for all Quantivex errors."""


class UnsupportedModelError(QuantivexError):
    """Raised when a model format or layer/operator is not supported."""


class InfeasibleConstraintsError(QuantivexError):
    """Raised when no precision policy satisfies the given constraints."""
