"""Security tests: credential redaction and safe error handling."""

from quantivex import OptimizationConfig


def test_api_key_redacted_in_repr() -> None:
    secret = "ojanvu-super-secret-key-12345"
    cfg = OptimizationConfig(optimizer="planck2", api_key=secret)
    assert secret not in repr(cfg)
    assert secret not in str(cfg)
