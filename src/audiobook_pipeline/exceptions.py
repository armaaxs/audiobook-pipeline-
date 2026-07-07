class AudiobookPipelineError(Exception):
    """Base exception for expected pipeline failures."""


class ProviderError(AudiobookPipelineError):
    """Raised when an external provider returns an invalid or failed response."""


class ValidationError(AudiobookPipelineError):
    """Raised when a manifest or provider payload fails pipeline validation."""
