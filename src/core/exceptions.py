"""Domain-specific exceptions enforcing non-negotiable system invariants."""


class APMError(Exception):
    """Base exception for the Autonomous Portfolio Management System."""


class InvariantViolationError(APMError):
    """Raised immediately if a post-trade or accounting invariant is breached."""


class ComplianceBreachError(APMError):
    """Raised when an unapproved or non-compliant trade attempts execution."""


class CorruptedMarketDataError(APMError):
    """Raised when market feed anomalies exceed recovery thresholds."""


class DuplicateProposalError(APMError):
    """Raised when an identical proposal_id is submitted more than once."""
