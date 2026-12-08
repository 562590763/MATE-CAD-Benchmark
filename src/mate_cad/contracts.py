"""Serializable functional contracts for generated CAD assemblies."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

_OBSERVABLE_QUANTITIES = {
    "origin_x",
    "origin_y",
    "origin_z",
    "rotation_z_degrees",
}


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _identifier(value: str, name: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(ch.isspace() for ch in result):
        raise ValueError(f"{name} must not contain whitespace")
    return result


@dataclass(frozen=True)
class NumericRange:
    lower: float
    upper: float

    def __post_init__(self) -> None:
        lower = _finite(self.lower, "lower")
        upper = _finite(self.upper, "upper")
        if lower > upper:
            raise ValueError("lower must be <= upper")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    default: float
    test_range: NumericRange
    unit: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _identifier(self.name, "parameter name"))
        default = _finite(self.default, "default")
        if not self.test_range.contains(default):
            raise ValueError(f"default for {self.name} is outside test_range")
        object.__setattr__(self, "default", default)


@dataclass(frozen=True)
class DriveSpec:
    name: str
    default: float
    test_range: NumericRange
    unit: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _identifier(self.name, "drive name"))
        default = _finite(self.default, "default")
        if not self.test_range.contains(default):
            raise ValueError(f"default for {self.name} is outside test_range")
        object.__setattr__(self, "default", default)


@dataclass(frozen=True)
class RequiredComponent:
    component_id: str
    role: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_id", _identifier(self.component_id, "component_id"))
        role = str(self.role).strip()
        if not role:
            raise ValueError("component role must not be empty")
        object.__setattr__(self, "role", role)


@dataclass(frozen=True)
class ObservableRef:
    component_id: str
    quantity: str
    connector_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_id", _identifier(self.component_id, "component_id"))
        quantity = str(self.quantity).strip().lower()
        if quantity not in _OBSERVABLE_QUANTITIES:
            raise ValueError(
                f"unsupported observable quantity {quantity!r}; "
                f"expected one of {sorted(_OBSERVABLE_QUANTITIES)}"
            )
        object.__setattr__(self, "quantity", quantity)
        if self.connector_id is not None:
            object.__setattr__(
                self,
                "connector_id",
                _identifier(self.connector_id, "connector_id"),
            )

    @property
    def key(self) -> str:
        if self.connector_id is not None:
            return f"{self.component_id}.connector.{self.connector_id}.{self.quantity}"
        return f"{self.component_id}.{self.quantity}"

    @classmethod
    def from_key(cls, key: str) -> ObservableRef:
        parts = str(key).split(".")
        if len(parts) == 2:
            return cls(parts[0], parts[1])
        if len(parts) == 4 and parts[1] == "connector":
            return cls(parts[0], parts[3], parts[2])
        raise ValueError(f"invalid observable key: {key}")


@dataclass(frozen=True)
class ValueRef:
    """Reference to an input or an observed assembly value."""

    source: str
    name: str

    def __post_init__(self) -> None:
        source = str(self.source).strip().lower()
        if source not in {"parameter", "drive", "observable"}:
            raise ValueError("source must be parameter, drive, or observable")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "name", _identifier(self.name, "value reference"))

    @classmethod
    def parameter(cls, name: str) -> ValueRef:
        return cls("parameter", name)

    @classmethod
    def drive(cls, name: str) -> ValueRef:
        return cls("drive", name)

    @classmethod
    def observable(cls, component_id: str, quantity: str) -> ValueRef:
        return cls("observable", ObservableRef(component_id, quantity).key)

    @classmethod
    def connector_observable(
        cls,
        component_id: str,
        connector_id: str,
        quantity: str,
    ) -> ValueRef:
        return cls(
            "observable",
            ObservableRef(component_id, quantity, connector_id).key,
        )


@dataclass(frozen=True)
class LinearTerm:
    ref: ValueRef
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "coefficient", _finite(self.coefficient, "coefficient"))


@dataclass(frozen=True)
class LinearAssertion:
    """Assert that sum(coefficient * referenced_value) + constant equals zero."""

    assertion_id: str
    terms: tuple[LinearTerm, ...]
    constant: float = 0.0
    tolerance: float = 1e-6
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assertion_id", _identifier(self.assertion_id, "assertion_id"))
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("linear assertion requires at least one term")
        if not all(isinstance(term, LinearTerm) for term in terms):
            raise TypeError("terms must contain LinearTerm values")
        tolerance = _finite(self.tolerance, "tolerance")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "constant", _finite(self.constant, "constant"))
        object.__setattr__(self, "tolerance", tolerance)

    def observable_refs(self) -> tuple[ObservableRef, ...]:
        refs: list[ObservableRef] = []
        for term in self.terms:
            if term.ref.source != "observable":
                continue
            refs.append(ObservableRef.from_key(term.ref.name))
        return tuple(refs)


@dataclass(frozen=True)
class ProductTerm:
    """One coefficient multiplied by one or more referenced values."""

    refs: tuple[ValueRef, ...]
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        refs = tuple(self.refs)
        if not refs:
            raise ValueError("product term requires at least one value reference")
        if not all(isinstance(ref, ValueRef) for ref in refs):
            raise TypeError("refs must contain ValueRef values")
        object.__setattr__(self, "refs", refs)
        object.__setattr__(self, "coefficient", _finite(self.coefficient, "coefficient"))


@dataclass(frozen=True)
class PolynomialAssertion:
    """Assert that a sum of value products plus a constant equals zero."""

    assertion_id: str
    terms: tuple[ProductTerm, ...]
    constant: float = 0.0
    tolerance: float = 1e-6
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assertion_id", _identifier(self.assertion_id, "assertion_id"))
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("polynomial assertion requires at least one term")
        if not all(isinstance(term, ProductTerm) for term in terms):
            raise TypeError("terms must contain ProductTerm values")
        tolerance = _finite(self.tolerance, "tolerance")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "constant", _finite(self.constant, "constant"))
        object.__setattr__(self, "tolerance", tolerance)

    def observable_refs(self) -> tuple[ObservableRef, ...]:
        refs: dict[str, ObservableRef] = {}
        for term in self.terms:
            for ref in term.refs:
                if ref.source != "observable":
                    continue
                observable = ObservableRef.from_key(ref.name)
                refs[observable.key] = observable
        return tuple(refs.values())


@dataclass(frozen=True)
class PolynomialBoundAssertion:
    """Assert that a polynomial expression lies inside one or both bounds."""

    assertion_id: str
    terms: tuple[ProductTerm, ...]
    constant: float = 0.0
    lower_bound: float | None = None
    upper_bound: float | None = None
    tolerance: float = 1e-6
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assertion_id", _identifier(self.assertion_id, "assertion_id"))
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("polynomial bound assertion requires at least one term")
        if not all(isinstance(term, ProductTerm) for term in terms):
            raise TypeError("terms must contain ProductTerm values")
        lower = None if self.lower_bound is None else _finite(self.lower_bound, "lower_bound")
        upper = None if self.upper_bound is None else _finite(self.upper_bound, "upper_bound")
        if lower is None and upper is None:
            raise ValueError("polynomial bound assertion requires at least one bound")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("lower_bound must be <= upper_bound")
        tolerance = _finite(self.tolerance, "tolerance")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "constant", _finite(self.constant, "constant"))
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "tolerance", tolerance)

    def observable_refs(self) -> tuple[ObservableRef, ...]:
        refs: dict[str, ObservableRef] = {}
        for term in self.terms:
            for ref in term.refs:
                if ref.source != "observable":
                    continue
                observable = ObservableRef.from_key(ref.name)
                refs[observable.key] = observable
        return tuple(refs.values())


@dataclass(frozen=True)
class PiecewiseLinearAssertion:
    """Compare an output with a scaled piecewise-linear function of one input."""

    assertion_id: str
    input_ref: ValueRef
    output_ref: ValueRef
    knots: tuple[tuple[float, float], ...]
    output_scale_ref: ValueRef | None = None
    tolerance: float = 1e-6
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assertion_id", _identifier(self.assertion_id, "assertion_id"))
        if not isinstance(self.input_ref, ValueRef) or not isinstance(self.output_ref, ValueRef):
            raise TypeError("input_ref and output_ref must be ValueRef values")
        if self.output_scale_ref is not None and not isinstance(self.output_scale_ref, ValueRef):
            raise TypeError("output_scale_ref must be a ValueRef")
        knots = tuple(
            (_finite(point[0], "knot input"), _finite(point[1], "knot output"))
            for point in self.knots
        )
        if len(knots) < 2:
            raise ValueError("piecewise assertion requires at least two knots")
        if any(right[0] <= left[0] for left, right in zip(knots, knots[1:], strict=False)):
            raise ValueError("piecewise knot inputs must be strictly increasing")
        tolerance = _finite(self.tolerance, "tolerance")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "tolerance", tolerance)

    def value_refs(self) -> tuple[ValueRef, ...]:
        refs = [self.input_ref, self.output_ref]
        if self.output_scale_ref is not None:
            refs.append(self.output_scale_ref)
        return tuple(refs)

    def observable_refs(self) -> tuple[ObservableRef, ...]:
        refs: dict[str, ObservableRef] = {}
        for ref in self.value_refs():
            if ref.source == "observable":
                observable = ObservableRef.from_key(ref.name)
                refs[observable.key] = observable
        return tuple(refs.values())


FunctionalAssertion = (
    LinearAssertion | PolynomialAssertion | PolynomialBoundAssertion | PiecewiseLinearAssertion
)


@dataclass(frozen=True)
class CollisionPolicy:
    required: bool = False
    max_allowed_penetration: float = 0.01
    excluded_pairs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        tolerance = _finite(self.max_allowed_penetration, "max_allowed_penetration")
        if tolerance < 0:
            raise ValueError("max_allowed_penetration must be non-negative")
        pairs: list[tuple[str, str]] = []
        for pair in self.excluded_pairs:
            if len(pair) != 2:
                raise ValueError("each excluded collision pair must contain two ids")
            left = _identifier(pair[0], "collision component id")
            right = _identifier(pair[1], "collision component id")
            if left == right:
                raise ValueError("collision pair cannot reference one component twice")
            pairs.append(tuple(sorted((left, right))))
        object.__setattr__(self, "max_allowed_penetration", tolerance)
        object.__setattr__(self, "excluded_pairs", tuple(dict.fromkeys(pairs)))


@dataclass(frozen=True)
class FunctionalContract:
    case_id: str
    description: str
    parameters: tuple[ParameterSpec, ...]
    drives: tuple[DriveSpec, ...]
    required_components: tuple[RequiredComponent, ...]
    assertions: tuple[FunctionalAssertion, ...]
    required_constraint_kinds: tuple[str, ...] = ()
    collision: CollisionPolicy = field(default_factory=CollisionPolicy)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _identifier(self.case_id, "case_id"))
        if not str(self.description).strip():
            raise ValueError("description must not be empty")
        for field_name in ("parameters", "drives", "required_components", "assertions"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
        self._check_unique("parameter", (item.name for item in self.parameters))
        self._check_unique("drive", (item.name for item in self.drives))
        self._check_unique("component", (item.component_id for item in self.required_components))
        self._check_unique("assertion", (item.assertion_id for item in self.assertions))
        parameter_names = {item.name for item in self.parameters}
        drive_names = {item.name for item in self.drives}
        for assertion in self.assertions:
            if isinstance(assertion, LinearAssertion):
                refs = tuple(term.ref for term in assertion.terms)
            elif isinstance(assertion, PiecewiseLinearAssertion):
                refs = assertion.value_refs()
            else:
                refs = tuple(ref for term in assertion.terms for ref in term.refs)
            for ref in refs:
                if ref.source == "parameter" and ref.name not in parameter_names:
                    raise ValueError(
                        f"assertion {assertion.assertion_id} references unknown parameter "
                        f"{ref.name}"
                    )
                if ref.source == "drive" and ref.name not in drive_names:
                    raise ValueError(
                        f"assertion {assertion.assertion_id} references unknown drive {ref.name}"
                    )
        kinds = tuple(str(kind).strip().lower() for kind in self.required_constraint_kinds)
        if any(not kind for kind in kinds):
            raise ValueError("required constraint kinds must not be empty")
        object.__setattr__(self, "required_constraint_kinds", kinds)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @staticmethod
    def _check_unique(kind: str, values: Iterable[str]) -> None:
        items = list(values)
        duplicates = sorted({value for value in items if items.count(value) > 1})
        if duplicates:
            raise ValueError(f"duplicate {kind} ids: {', '.join(duplicates)}")

    def observable_refs(self) -> tuple[ObservableRef, ...]:
        refs: dict[str, ObservableRef] = {}
        for assertion in self.assertions:
            for ref in assertion.observable_refs():
                refs[ref.key] = ref
        return tuple(refs.values())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
