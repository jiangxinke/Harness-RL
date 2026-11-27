"""Role/backend and role/loss policies for StackPlanner training modes."""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Iterable

from .config import TrainingConfig, TrainingMode


class Backend(str, enum.Enum):
    ACTOR = "actor"
    FROZEN = "frozen"


@dataclasses.dataclass(frozen=True, slots=True)
class RoleRoute:
    role: str
    backend: Backend
    trainable: bool


def _normalize_role(role: str | None) -> str:
    return str(role).strip().lower().replace("_", "-")


def is_central_role(role: str | None) -> bool:
    return _normalize_role(role) in {"central", "central-agent"}


class RoleRouter:
    """Resolve routing from runtime-discovered policy roles.

    Backend selection and loss eligibility are intentionally independent.
    Overrides can therefore run a role through the actor with its tokens frozen,
    or through a frozen backend for an ablation, without changing presets.
    """

    def __init__(
        self,
        mode: TrainingMode,
        policy_roles: Iterable[str],
        overrides: dict[str, dict] | None = None,
        *,
        force_actor: bool = False,
    ) -> None:
        self.mode = TrainingMode(mode)
        self.policy_roles = frozenset(_normalize_role(role) for role in policy_roles)
        self.overrides = {_normalize_role(role): dict(value) for role, value in (overrides or {}).items()}
        self.force_actor = force_actor

    def route(self, role: str) -> RoleRoute:
        normalized = _normalize_role(role)
        is_central = is_central_role(normalized)
        is_policy_role = is_central or normalized in self.policy_roles
        if self.mode is TrainingMode.SHARED_ALL_AGENTS and is_policy_role:
            route = RoleRoute(role=role, backend=Backend.ACTOR, trainable=True)
        elif is_central:
            route = RoleRoute(role=role, backend=Backend.ACTOR, trainable=True)
        else:
            route = RoleRoute(role=role, backend=Backend.FROZEN, trainable=False)
        override = self.overrides.get(normalized)
        if override:
            route = RoleRoute(
                role=role,
                backend=Backend(override.get("backend", route.backend.value)),
                trainable=bool(override.get("trainable", route.trainable)),
            )
        return dataclasses.replace(route, backend=Backend.ACTOR) if self.force_actor else route

    def table(self) -> list[dict[str, object]]:
        roles = ["central", *(role for role in sorted(self.policy_roles) if role != "central")]
        return [dataclasses.asdict(self.route(role)) for role in roles]


def training_routes(config: TrainingConfig, policy_roles: Iterable[str]) -> RoleRouter:
    """Keep DCC training on Central and reproduce shared serving in rollout-only runs."""
    if config.dcc_merge == "off":
        return RoleRouter(config.mode, policy_roles, config.role_overrides)

    router = RoleRouter(TrainingMode.CENTRAL_ONLY, policy_roles, force_actor=config.rollout_only)
    for role, override in config.role_overrides.items():
        route = router.route(role)
        if (Backend(override.get("backend", route.backend)) is not route.backend
                or bool(override.get("trainable", route.trainable)) != route.trainable):
            raise ValueError(f"DCC role override for {role!r} conflicts with Central-only training")
    return router
