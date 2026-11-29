from features.base import FeatureMap, TabulatedFeatureMap
from features.fourier import FourierBasis
from features.polynomial import PolynomialBasis

# Feature maps by name, so command-line tools and parameter sweeps can choose one with a string.
FEATURES: dict[str, type[FeatureMap]] = {
    "polynomial": PolynomialBasis,
    "fourier": FourierBasis,
}


def make_features(name: str, n_states: int, **kwargs) -> FeatureMap:
    """Build a feature map by name.

    Args:
        name (str): A key of FEATURES: "polynomial" or "fourier".
        n_states (int): Number of non-terminal states.
        **kwargs: Passed to the feature map: order=5 and optional coords (an (n_states, k)
            array in [0, 1]).

    Raises:
        ValueError: If name is not a known feature map.

    Returns:
        FeatureMap: The feature map.
    """
    try:
        cls = FEATURES[name]
    except KeyError:
        raise ValueError(f"unknown features {name!r}; choose from {sorted(FEATURES)}") from None
    return cls(n_states=n_states, **kwargs)


__all__ = [
    "FEATURES",
    "FeatureMap",
    "FourierBasis",
    "PolynomialBasis",
    "TabulatedFeatureMap",
    "make_features",
]
