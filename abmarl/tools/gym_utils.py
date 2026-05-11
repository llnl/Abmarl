from gymnasium.spaces import Space, Discrete, MultiBinary, MultiDiscrete, Dict, Tuple
from gymnasium.spaces import Box as GymBox
import numpy as np


class Box(GymBox):
    """
    Enhanced functionality of the Box space.
    """
    @staticmethod
    def _replace_integer_inf(bound, dtype, sign):
        if np.isscalar(bound):
            inf = np.isneginf(bound) if sign == '-' else np.isposinf(bound)
            if inf:
                dtype_info = np.iinfo(dtype)
                return dtype_info.min + 2 if sign == '-' else dtype_info.max - 2
            return bound
        bound = np.asarray(bound)
        if not np.issubdtype(bound.dtype, np.floating):
            return bound
        dtype_info = np.iinfo(dtype)
        limit = dtype_info.min + 2 if sign == '-' else dtype_info.max - 2
        inf_mask = np.isneginf(bound) if sign == '-' else np.isposinf(bound)
        if not inf_mask.any():
            return bound
        processed = np.empty(bound.shape, dtype=dtype)
        processed[inf_mask] = limit
        processed[~inf_mask] = bound[~inf_mask].astype(dtype)
        return processed

    def __init__(self, low, high, shape=None, dtype=np.float32, seed=None):
        dtype = np.dtype(dtype)
        if np.issubdtype(dtype, np.integer):
            low = self._replace_integer_inf(low, dtype, '-')
            high = self._replace_integer_inf(high, dtype, '+')
        super().__init__(low, high, shape=shape, dtype=dtype, seed=seed)

    def contains(self, x) -> bool:
        if type(x) is int:
            x = np.array([x], dtype=int)
        elif type(x) is float:
            x = np.array([x], dtype=float)
        elif not isinstance(x, np.ndarray):
            x = np.asarray(x, dtype=self.dtype)

        return bool(
            np.can_cast(x.dtype, self.dtype) and
            x.shape == self.shape and
            np.all(x >= self.low) and
            np.all(x <= self.high)
        )


def check_space(space, strict=False):
    """
    Ensure that the space is a gym Space, including all nested spaces.

    strict (bool), default False:
        If strict is True, then the recursion rule is that every subspace must be
        a gym space. If strict is False, then the recursion rule is that every subspace
        must be a gym space OR a dict or tuple. In this way, we allow the space
        to be iteratively built and assume that the final wrapping to Dict or Tuple
        has yet to occur.
    """
    if isinstance(space, (Discrete, MultiDiscrete, MultiBinary, GymBox)):
        return True
    elif isinstance(space, Dict):
        return all([check_space(sub_space) for sub_space in space.spaces.values()])
    elif isinstance(space, Tuple):
        return all([check_space(sub_space) for sub_space in space.spaces])
    elif not strict:
        if isinstance(space, dict):
            return all([check_space(sub_space) for sub_space in space.values()])
        elif isinstance(space, tuple):
            return all([check_space(sub_space) for sub_space in space])
    else:
        return False


def make_dict(space):
    """
    Convert a hierarchical space into a gym space by recursively moving through
    the layers and converting the subspaces to gym spaces. Unsafe, modifies the
    items of the input as it moves through them.
    """
    assert isinstance(space, (dict, Space)), "Cannot convert this to a Dict."
    for key, subspace in space.items():
        if isinstance(subspace, dict):
            space[key] = make_dict(subspace)
        else:
            assert isinstance(subspace, Space), "Cannot convert this to a Dict."

    return Dict(space) if type(space) is dict else space
