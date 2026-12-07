from typing import Callable, Iterable, Any


class EngineFallbackPlan:
    def __init__(self, candidates: Iterable[dict[str, Any]]):
        self.candidates = list(candidates)
        self.attempted = []
        self.failure_reasons = {}
        self.selected = None

    def run(
        self,
        validator: Callable[[dict[str, Any]], bool],
        *,
        activator: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Legacy compatibility method only; not used for production engine selection."""
        for candidate in self.candidates:
            candidate_id = candidate.get("id", candidate.get("engine", "unknown"))
            try:
                if candidate.get("inference_verified") is not True:
                    self.failure_reasons[candidate_id] = (
                        "candidate rejected: real inference validation not completed"
                    )
                    continue
                if activator is not None:
                    activator(candidate)
                if validator(candidate):
                    self.selected = candidate
                    return {
                        "selected": candidate,
                        "attempted": self.attempted,
                        "failure_reasons": self.failure_reasons,
                    }
                self.failure_reasons[candidate_id] = "real inference validation returned false"
            except Exception as exc:
                self.failure_reasons[candidate_id] = f"{type(exc).__name__}: {exc}"
            finally:
                self.attempted.append(candidate_id)
        return {
            "selected": None,
            "attempted": self.attempted,
            "failure_reasons": self.failure_reasons,
        }

    def run_real_inference(
        self,
        initializer: Callable[[dict[str, Any]], Any],
        inference_validator: Callable[[Any, dict[str, Any]], bool],
        cleanup: Callable[[Any, dict[str, Any]], None],
    ) -> dict[str, Any]:
        active_resource = None
        for candidate in self.candidates:
            candidate_id = candidate.get("id", candidate.get("name", "unknown"))
            resource = None
            cleaned = False
            try:
                resource = initializer(candidate)
                result = inference_validator(resource, candidate)
                if isinstance(result, bool) or not isinstance(result, dict):
                    raise RuntimeError(
                        "candidate rejected: inference validation must return an explicit result"
                    )
                if not (
                    result.get("success") is True
                    and result.get("inference_verified") is True
                    and result.get("output_valid") is True
                ):
                    raise RuntimeError(
                        "candidate rejected: explicit successful real inference validation not present"
                    )
                self.selected = candidate
                active_resource = resource
                return {
                    "selected": candidate,
                    "active_resource": active_resource,
                    "attempted": self.attempted,
                    "failure_reasons": self.failure_reasons,
                }
            except Exception as exc:
                self.failure_reasons[candidate_id] = f"{type(exc).__name__}: {exc}"
                if resource is not None:
                    try:
                        cleanup(resource, candidate)
                        cleaned = True
                    except Exception as cleanup_exc:
                        cleaned = True
                        self.failure_reasons[candidate_id] += (
                            f"; cleanup failed: {type(cleanup_exc).__name__}: {cleanup_exc}"
                        )
            finally:
                self.attempted.append(candidate_id)
        return {
            "selected": None,
            "active_resource": None,
            "attempted": self.attempted,
            "failure_reasons": self.failure_reasons,
        }
