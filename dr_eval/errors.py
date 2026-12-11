"""Tool error types. The loop turns an LLMToolException into an error tool result the model reads."""


# Port of the original harness's LLMToolException.
class LLMToolException(Exception):
    """Recoverable tool error - passed back to the model as an error message."""

    pass


# Port of the original harness's APICredentialError.
class APICredentialError(Exception):
    """API credential or payment error - should always fail fast, never silently skipped."""

    pass
