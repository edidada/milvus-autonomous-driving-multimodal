"""Small typed registry used for pluggable, configuration-driven components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class _Entry(Generic[T]):
    name: str
    factory: Callable[..., T]
    default_dim: int | None = None


class Registry(Generic[T]):
    """Name -> factory registry with alias support and guarded overrides."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._entries: dict[str, _Entry[T]] = {}
        self._aliases: dict[str, str] = {}

    def _resolve_name(self, name: str) -> str:
        key = name.strip().lower()
        return self._aliases.get(key, key)

    def register(
        self,
        name: str,
        factory: Callable[..., T],
        *,
        default_dim: int | None = None,
        aliases: tuple[str, ...] = (),
        replace: bool = False,
    ) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError(f"{self._kind} name must not be empty")
        if default_dim is not None and default_dim <= 0:
            raise ValueError("default_dim must be a positive integer")
        if key in self._entries and not replace:
            raise ValueError(f"{self._kind} {key!r} is already registered")
        for alias in aliases:
            alias_key = alias.strip().lower()
            if not alias_key:
                raise ValueError(f"{self._kind} alias must not be empty")
            if alias_key == key or alias_key in self._entries:
                raise ValueError(f"{self._kind} alias {alias!r} conflicts with an existing name")
            existing = self._aliases.get(alias_key)
            if existing is not None and existing != key and not replace:
                raise ValueError(f"{self._kind} alias {alias!r} is already registered")
        self._entries[key] = _Entry(name=key, factory=factory, default_dim=default_dim)
        for alias in aliases:
            self._aliases[alias.strip().lower()] = key

    def get(self, name: str) -> _Entry[T]:
        key = self._resolve_name(name)
        try:
            return self._entries[key]
        except KeyError as exc:
            available = ", ".join(self.names()) or "<none>"
            raise ValueError(
                f"unsupported {self._kind} {name!r}; available: {available}"
            ) from exc

    def create(self, name: str, /, **kwargs: object) -> T:
        entry = self.get(name)
        return entry.factory(**kwargs)

    def default_dim(self, name: str) -> int | None:
        return self.get(name).default_dim

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def __contains__(self, name: str) -> bool:
        return self._resolve_name(str(name)) in self._entries