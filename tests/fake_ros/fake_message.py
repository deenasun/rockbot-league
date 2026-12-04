from typing import ClassVar

"""Base class for the fake ROS messages.

Fields are type-checked the way rclpy checks them, so code that passes here does not trip an AssertionError on the
lab machine: a float field takes a Python float or numpy float64 (not an int, not float32), an int field a Python int
(not numpy int64), a bool field a Python bool (not numpy bool_), and an unbounded sequence a list, tuple or
array.array (not a numpy array). Fixed-size float arrays are numpy float64 arrays, as in rclpy.
"""

import array

import numpy as np

FLOAT_TYPES = ("float32", "float64")
INT_TYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")


def default_value(spec):
    if isinstance(spec, tuple):
        kind = spec[0]
        if kind == "sequence":
            element = spec[1]
            if element in FLOAT_TYPES:
                return array.array("f" if element == "float32" else "d")
            if element == "uint8":
                return array.array("B")
            return []
        if kind == "array":
            return np.zeros(spec[2], dtype=np.float64)
        raise ValueError(f"bad field spec {spec}")
    if spec in FLOAT_TYPES:
        return 0.0
    if spec in INT_TYPES:
        return 0
    if spec == "bool":
        return False
    if spec == "string":
        return ""
    return spec()


def check_scalar(name, spec, value):
    if spec in FLOAT_TYPES:
        assert isinstance(value, float), (
            f"The '{name}' field must be of type 'float', got {type(value).__name__}"
        )
    elif spec in INT_TYPES:
        assert isinstance(value, int), (
            f"The '{name}' field must be of type 'int', got {type(value).__name__}"
        )
    elif spec == "bool":
        assert isinstance(value, bool), (
            f"The '{name}' field must be of type 'bool', got {type(value).__name__}"
        )
    elif spec == "string":
        assert isinstance(value, str), (
            f"The '{name}' field must be of type 'str', got {type(value).__name__}"
        )
    else:
        assert isinstance(value, spec), (
            f"The '{name}' field must be a sub message of type '{spec.__name__}'"
        )


def convert(name, spec, value):
    if not isinstance(spec, tuple):
        check_scalar(name, spec, value)
        return value
    kind = spec[0]
    if kind == "array":
        if isinstance(value, np.ndarray):
            assert value.dtype == np.float64, (
                f"The '{name}' numpy.ndarray() must have the dtype of 'numpy.float64'"
            )
            assert value.size == spec[2], (
                f"The '{name}' numpy.ndarray() must have a size of {spec[2]}"
            )
            return value
        assert isinstance(value, (list, tuple)) and len(value) == spec[2], (
            f"The '{name}' field must have {spec[2]} values"
        )
        for item in value:
            check_scalar(name, spec[1], item)
        return np.array(value, dtype=np.float64)
    element = spec[1]
    if isinstance(value, array.array):
        return value
    if element == "uint8" and isinstance(value, (bytes, bytearray)):
        return array.array("B", value)
    assert isinstance(value, (list, tuple)), (
        f"The '{name}' field must be a set or sequence, got {type(value).__name__}"
    )
    for item in value:
        check_scalar(name, element, item)
    if element in FLOAT_TYPES:
        return array.array("f" if element == "float32" else "d", value)
    if element == "uint8":
        return array.array("B", value)
    return list(value)


class Message:
    _fields: ClassVar[dict] = {}

    def __init__(self, **kwargs):
        for name, spec in self._fields.items():
            object.__setattr__(self, name, default_value(spec))
        for name, value in kwargs.items():
            setattr(self, name, value)

    def __setattr__(self, name, value):
        if name not in self._fields:
            raise AttributeError(f"{type(self).__name__} has no field '{name}'")
        object.__setattr__(self, name, convert(name, self._fields[name], value))

    def __eq__(self, other):
        if type(self) is not type(other):
            return False
        for name in self._fields:
            mine, theirs = getattr(self, name), getattr(other, name)
            if isinstance(mine, np.ndarray):
                if not np.array_equal(mine, theirs):
                    return False
            elif mine != theirs:
                return False
        return True

    def __repr__(self):
        parts = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._fields)
        return f"{type(self).__name__}({parts})"
