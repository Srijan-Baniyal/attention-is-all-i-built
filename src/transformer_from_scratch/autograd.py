"""A minimal scalar reverse-mode autodiff engine for educational use."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable


class Value:
    """A scalar value and the local graph needed for reverse-mode gradients."""

    __slots__ = ("_backward", "_prev", "data", "grad")

    def __init__(
        self,
        data: float,
        _children: Iterable[Value] = (),
        _backward: Callable[[], None] | None = None,
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._prev = tuple(_children)
        self._backward = _backward or (lambda: None)

    @staticmethod
    def _coerce(other: Value | float) -> Value:
        return other if isinstance(other, Value) else Value(float(other))

    def __add__(self, other: Value | float) -> Value:
        other = self._coerce(other)
        out = Value(self.data + other.data, (self, other))

        def backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + -self._coerce(other)

    def __rsub__(self, other: Value | float) -> Value:
        return self._coerce(other) - self

    def __mul__(self, other: Value | float) -> Value:
        other = self._coerce(other)
        out = Value(self.data * other.data, (self, other))

        def backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        return self * (self._coerce(other) ** -1)

    def __rtruediv__(self, other: Value | float) -> Value:
        return self._coerce(other) / self

    def __pow__(self, exponent: float) -> Value:
        out = Value(self.data**exponent, (self,))

        def backward() -> None:
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = backward
        return out

    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,))

        def backward() -> None:
            self.grad += out.data * out.grad

        out._backward = backward
        return out

    def log(self) -> Value:
        out = Value(math.log(self.data), (self,))

        def backward() -> None:
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,))

        def backward() -> None:
            if self.data > 0.0:
                self.grad += out.grad

        out._backward = backward
        return out

    def backward(self) -> None:
        topo: list[Value] = []
        visited: set[int] = set()

        def build(value: Value) -> None:
            identity = id(value)
            if identity not in visited:
                visited.add(identity)
                for parent in value._prev:
                    build(parent)
                topo.append(value)

        build(self)
        self.grad = 1.0
        for value in reversed(topo):
            value._backward()

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"


def value_sum(values: Iterable[Value]) -> Value:
    result = Value(0.0)
    for value in values:
        result = result + value
    return result
