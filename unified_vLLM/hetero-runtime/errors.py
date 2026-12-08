"""Lets the caller tell apart the kind of error, the stage that failed and the remedy."""


class UnifiedVLLMError(RuntimeError):
    code = "INTERNAL_ERROR"

    def __init__(self, message, *, stage="unknown", action="로그를 확인하세요."):
        self.stage = stage
        self.action = action
        super().__init__(message)

    def to_dict(self):
        return {"code": self.code, "message": str(self),
                "stage": self.stage, "action": self.action}


class ConfigurationError(UnifiedVLLMError):
    code = "CONFIGURATION_ERROR"


class DeviceNotFoundError(UnifiedVLLMError):
    code = "DEVICE_NOT_FOUND"


class RuntimeMissingError(UnifiedVLLMError):
    code = "RUNTIME_MISSING"


class UnsupportedConfigurationError(UnifiedVLLMError):
    code = "UNSUPPORTED_CONFIGURATION"


class ModelLoadError(UnifiedVLLMError):
    code = "MODEL_LOAD_FAILED"


class OutOfMemoryError(UnifiedVLLMError):
    code = "OUT_OF_MEMORY"


class PortInUseError(UnifiedVLLMError):
    code = "PORT_IN_USE"


class InferenceError(UnifiedVLLMError):
    code = "INFERENCE_FAILED"


def engine_error(message, *, stage):
    """Keeps the message of the underlying library and classifies only known memory errors."""
    lower = message.lower()
    if "out of memory" in lower or "no available memory" in lower:
        return OutOfMemoryError(message, stage=stage,
                                action="가용 장치 메모리와 모델 크기를 확인하세요.")
    if "address already in use" in lower or "errno 98" in lower:
        return PortInUseError(message, stage=stage, action="사용 중인 포트를 확인하세요.")
    if "modulenotfounderror" in lower or "no module named" in lower:
        return RuntimeMissingError(message, stage=stage, action="백엔드 Python의 의존성을 확인하세요.")
    error_type = ModelLoadError if stage == "load" else InferenceError
    return error_type(message, stage=stage,
                      action="모델 경로, 백엔드 로그, vLLM 0.28.0 설치를 확인하세요.")
