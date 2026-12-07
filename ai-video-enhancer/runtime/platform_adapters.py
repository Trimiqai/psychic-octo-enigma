from abc import ABC, abstractmethod
from typing import Any


class PlatformAdapter(ABC):
    name: str
    supported_platform: str
    supported_architecture: str

    @abstractmethod
    def detect(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def compatible_runtime_candidates(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def validate_model(self, model_metadata: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def select_engine(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def release_resources(self) -> None:
        raise NotImplementedError
