"""MATE-CAD public API."""

from .contracts import (
    CollisionPolicy,
    DriveSpec,
    FunctionalContract,
    LinearAssertion,
    LinearTerm,
    NumericRange,
    ObservableRef,
    ParameterSpec,
    PiecewiseLinearAssertion,
    PolynomialAssertion,
    PolynomialBoundAssertion,
    ProductTerm,
    RequiredComponent,
    ValueRef,
)
from .evaluator import EvaluationConfig, EvaluationReport, evaluate_candidate

__all__ = [
    "CollisionPolicy",
    "DriveSpec",
    "EvaluationConfig",
    "EvaluationReport",
    "FunctionalContract",
    "LinearAssertion",
    "LinearTerm",
    "NumericRange",
    "ObservableRef",
    "ParameterSpec",
    "PiecewiseLinearAssertion",
    "PolynomialAssertion",
    "PolynomialBoundAssertion",
    "ProductTerm",
    "RequiredComponent",
    "ValueRef",
    "evaluate_candidate",
]

__version__ = "0.1.0"
