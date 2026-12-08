def _runtime_service():
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as e:
        raise ImportError(
            "IBM Quantum access needs the optional 'qiskit-ibm-runtime' package. "
            "Install it with: pip install GQNN[ibm]"
        ) from e
    return QiskitRuntimeService


class QiskitServiceManager:
    """Save / load IBM Quantum credentials (requires ``pip install GQNN[ibm]``)."""

    def __init__(self):
        self.provider = None

    def save_account(self, api_key: str, channel: str, instance: str, **kwargs):
        service = _runtime_service()
        try:
            service.save_account(token=api_key, channel=channel, instance=instance, **kwargs)
            self.provider = service()
            return "Account is saved successfully."
        except Exception as e:
            return f"Error saving account: {e}"

    def load_account(self):
        service = _runtime_service()
        try:
            self.provider = service()
            return "Account is loaded successfully."
        except Exception as e:
            return f"Error loading account: {e}"
