"""Type hints for simplifying and unifying PTtools code.

Many PTtools functions accept both floats and Numpy arrays, and return a float if all of their arguments are floats,
and an array if at least one of their arguments is an array.
Python has no dedicated syntax for such a dependency between the argument and return types,
but it can be expressed with a type parameter that is bound to this type:

.. code-block:: python

    @njit
    def v_shock[T: FloatOrArr](xi: T, cs: T | float = CS0) -> T:
        return (3 * xi ** 2 - cs ** 2) / (2 * xi)  # pyrefly: ignore[bad-return]

The type checker solves the type parameter as the join of the argument types,
which gives ``float`` when all of the arguments are floats and :py:data:`FloatArr` when they all are arrays.
The auxiliary arguments are declared as ``T | float`` instead of ``T``,
so that passing a float for them does not widen the solution of ``T``.
This is required for the type parameter to propagate through generic callers such as

.. code-block:: python

    @njit
    def v_shock_bag[T: FloatOrArr](xi: T) -> T:
        return v_shock(xi, CS0)

The type checker cannot infer that the arithmetic within the function body preserves ``T``,
and therefore the return values have to be either cast with ``typing.cast()``
or marked with a ``# pyrefly: ignore[bad-return]`` comment.
The comment is preferred, since ``typing.cast()`` is a function call
that Numba cannot compile and that adds overhead elsewhere.
Note that a ``# type: ignore[...]`` comment would silence *all* the errors on its line,
since Pyrefly does not recognise the error codes of Mypy,
whereas ``# pyrefly: ignore[bad-return]`` silences only the return type error.

Similarly, functions whose array arguments must have the same shape,
e.g. as they are combined elementwise, can declare it with a type parameter for the shape
and the generic type alias :py:data:`FloatArrShaped`:

.. code-block:: python

    @njit
    def lam_kinetic[S: th.Shape](
            v: FloatArrShaped[S], w: FloatArrShaped[S], w_bar: float) -> FloatArrShaped[S]:
        return w * v * v / ((1 - v * v) * w_bar)  # pyrefly: ignore[bad-return]

The type checker then solves ``S`` as the shape of the arguments,
e.g. :py:data:`Shape1D` for :py:data:`FloatArr1D`, and gives the return value the same shape.
The shapes of the results of NumPy arithmetic are not tracked by the type stubs of NumPy,
and therefore the return values have to be marked with a ``# pyrefly: ignore[bad-return]`` comment as above.

There are two exceptions to the pattern of ``T: FloatOrArr``:

- Pyrefly is currently unable to verify overrides of methods that have a ``T | float`` argument,
  so for the methods of the :py:class:`pttools.models.model.Model` classes
  the auxiliary arguments are declared as :py:data:`FloatOrArr` instead.
- ``numba.extending.overload()`` requires the typing function and its implementations
  to have identical parameter annotations,
  so the scalar and array implementations of an overloaded function keep the :py:data:`FloatOrArr` annotations,
  and only the public function that dispatches between them is made generic.
"""

import sys
import typing as tp

__all__ = [
    "IS_DOCS",
    "TYPE_CHECKING_OR_DOCS",
    "AxesArr1D",
    "AxesArr2D",
    "AxesArr3D",
    "Bool",
    "BoolArr",
    "BoolArr1D",
    "BoolArr2D",
    "CS2CFuncType",
    "CS2Fun",
    "CS2FunScalarPtr",
    "FSolveOutput",
    "FigArr1D",
    "FigArr2D",
    "Float64",
    "FloatArr",
    "FloatArr1D",
    "FloatArr1DOrList",
    "FloatArr1DU",
    "FloatArr2D",
    "FloatArr3D",
    "FloatArr4D",
    "FloatArrShaped",
    "FloatArrU",
    "FloatOrArr",
    "FloatOrArr1D",
    "FloatOrArr1D2D",
    "FloatOrArr1DU",
    "FloatOrArrNumba",
    "FloatOrArrU",
    "FloatU",
    "Int",
    "IntArr1D",
    "IntArr2D",
    "IntOrArr",
    "Interpolation",
    "NumbaFunc",
    "ODESolver",
    "Shape",
    "Shape1D",
    "Shape2D",
    "Shape3D",
    "Shape4D",
    "UFloat",
    "UFloatArr",
    "UFloatArr1D",
    "UFloatOrArr",
    "UFloatOrArr1D",
    "VWXi",
]

#: Whether the documentation is being built with Sphinx.
#: Sphinx is imported before the modules that it documents, and therefore it's in ``sys.modules`` when they are.
IS_DOCS: bool = "sphinx" in sys.modules
#: Whether the type hints are being evaluated, i.e. when type checking or building the documentation with Sphinx.
#: Sphinx evaluates the type hints, including the values of the type aliases, to document them.
#: The imports that are needed only for the type hints can be done ``if TYPE_CHECKING_OR_DOCS``
#: to avoid their import time otherwise.
#: The imports that would cause circular imports have to be done ``if tp.TYPE_CHECKING`` instead.
#: As the annotations of functions and module-level variables are evaluated
#: when the module is imported before Python 3.14, the modules that import names only for them
#: use ``from __future__ import annotations``, so that the annotations do not have to be quoted.
TYPE_CHECKING_OR_DOCS: bool = tp.TYPE_CHECKING or IS_DOCS

# These are used only in the type aliases, which are evaluated lazily,
# and therefore importing the type hints does not import Matplotlib, Numba, NumPy, SciPy and uncertainties.
if TYPE_CHECKING_OR_DOCS:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numba.core.registry import CPUDispatcher
    import numpy as np
    from numpy.typing import NDArray
    from scipy.integrate import OdeSolver
    import uncertainties

# This adds quite a bit of startup time when only the type hints are needed, and not the rest of PTtools.
# from pttools.speedup.numba_wrapper import CPUDispatcher

# -----
# Uncertainties
# -----
# This cannot be inside the block above, as UFloat is needed also at runtime,
# e.g. for the annotations of the constants of pttools.omgw0.const.
if tp.TYPE_CHECKING:
    # The uncertainties package creates the arithmetic operators of its floats dynamically,
    # and therefore the type checker would consider all arithmetic with them to be unsupported.
    type UFloat = tp.Any
else:
    #: Float with an uncertainty of the uncertainties package,
    #: e.g. the constants with the suffix ``_U`` of :py:mod:`pttools.omgw0.const`
    type UFloat = uncertainties.UFloat

# -----
# Array shapes
# -----
#: Shape of a Numpy array of any number of dimensions
type Shape = tuple[int, ...]
#: Shape of a 1D Numpy array
type Shape1D = tuple[int]
#: Shape of a 2D Numpy array
type Shape2D = tuple[int, int]
#: Shape of a 3D Numpy array
type Shape3D = tuple[int, int, int]
#: Shape of a 4D Numpy array
type Shape4D = tuple[int, int, int, int]

# -----
# Function and object types
# -----
# These are object arrays. Numpy typing has no way of expressing the element type of an object array,
# but declaring the element type here does give the correct types when the arrays are indexed.
# The ignore comments are needed, since Matplotlib objects are not subclasses of np.generic.
type AxesArr1D = np.ndarray[Shape1D, np.dtype[Axes]]  # pyrefly: ignore[bad-specialization]
type AxesArr2D = np.ndarray[Shape2D, np.dtype[Axes]]  # pyrefly: ignore[bad-specialization]
type AxesArr3D = np.ndarray[Shape3D, np.dtype[Axes]]  # pyrefly: ignore[bad-specialization]
type FigArr1D = np.ndarray[Shape1D, np.dtype[Figure]]  # pyrefly: ignore[bad-specialization]
type FigArr2D = np.ndarray[Shape2D, np.dtype[Figure]]  # pyrefly: ignore[bad-specialization]
#: Numba function
type NumbaFunc = tp.Callable | CPUDispatcher
#: ODE solver specifier
type ODESolver = OdeSolver | type[OdeSolver] | tp.Callable | str

# -----
# Numerical types
# -----
type Bool = np.dtype[np.bool_]
type BoolArr = NDArray[np.bool_]
type BoolArr1D = np.ndarray[Shape1D, Bool]
type BoolArr2D = np.ndarray[Shape2D, Bool]
# np.float64 is a subclass of float, so for scalars specifying "float" is sufficient.
type Float64 = np.dtype[np.float64]
#: Numpy array of floats
type FloatArr = NDArray[np.float64]
#: 1D Numpy array of floats
type FloatArr1D = np.ndarray[Shape1D, Float64]
type FloatArr1DOrList = FloatArr1D | list[float]
type FloatArr2D = np.ndarray[Shape2D, Float64]
type FloatArr3D = np.ndarray[Shape3D, Float64]
type FloatArr4D = np.ndarray[Shape4D, Float64]
#: Numpy array of floats with the shape ``S``, e.g. ``FloatArrShaped[Shape1D]`` is :py:data:`FloatArr1D`.
#: This is used with a type parameter for arrays that must have the same shape, see the module docstring.
type FloatArrShaped[S: Shape] = np.ndarray[S, Float64]
# Float list or a Numpy array
# FloatListOrArr = list[tp.Union[float, Float64] | np.ndarray
#: Float or a Numpy array of floats
type FloatOrArr = float | FloatArr
#: Float or a 1D Numpy array of floats
type FloatOrArr1D = float | FloatArr1D
type FloatOrArr1D2D = FloatOrArr1D | FloatArr2D
#: The return type of Numba function that returns a float or a Numpy array
type FloatOrArrNumba = float | FloatArr | NumbaFunc

# Arrays of floats with uncertainties are object arrays.
# As for the arrays of Matplotlib objects above, declaring the element type gives the correct types when indexed.
#: Float or a float with an uncertainty, see :py:data:`UFloat`
type FloatU = float | UFloat
#: Numpy array of floats with uncertainties, see :py:data:`UFloat`
type UFloatArr = NDArray[UFloat]
#: 1D Numpy array of floats with uncertainties, see :py:data:`UFloat`
type UFloatArr1D = np.ndarray[Shape1D, np.dtype[UFloat]]
#: Float with an uncertainty or a Numpy array of them
type UFloatOrArr = UFloat | UFloatArr
#: Float with an uncertainty or a 1D Numpy array of them
type UFloatOrArr1D = UFloat | UFloatArr1D
#: Numpy array of floats, or of floats with uncertainties
type FloatArrU = FloatArr | UFloatArr
#: 1D Numpy array of floats, or of floats with uncertainties
type FloatArr1DU = FloatArr1D | UFloatArr1D
#: Float or a float with an uncertainty, or a Numpy array of either of them
type FloatOrArrU = float | UFloatOrArr | FloatArr
#: Float or a float with an uncertainty, or a 1D Numpy array of either of them
type FloatOrArr1DU = float | UFloatOrArr1D | FloatArr1D

#: Integer or a NumPy array of integers
type Int = np.dtype[np.int_]
type IntArr1D = np.ndarray[Shape1D, Int]
type IntArr2D = np.ndarray[Shape2D, Int]
type IntOrArr = int | NDArray[np.int_]

type VWXi = tuple[FloatArr1D, FloatArr1D, FloatArr1D]

# -----
# CS2
# -----
#: Type of $c_s^2$ function
type CS2Fun = tp.Callable[[FloatOrArr, FloatOrArr], FloatOrArr] | CPUDispatcher
#: Pointer to a $c_s^2$ function, i.e. the address of a Numba cfunc
type CS2FunScalarPtr = int
#: Python type of a $c_s^2$ ctypes function pointer instance,
#: as created by calling :py:data:`pttools.bubble.cs2.CS2CFunc`
type CS2CFuncType = tp.Callable[[float, float], float]

# -----
# Other
# -----
type FSolveOutput = tuple[NDArray, tp.Mapping[str, tp.Any], int, str]
type Interpolation = tp.Literal["nearest", "linear", "cubic"]
