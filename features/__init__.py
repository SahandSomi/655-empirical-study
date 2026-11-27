from features.base import FeatureMap
from features.state_aggregation import StateAggregation

# Feature maps by name, so command-line tools and parameter sweeps can choose one with a string.
# Next step: "polynomial" and "fourier" (Sutton & Barto, Section 9.5).
FEATURES: dict[str, type[FeatureMap]] = {
    "aggregation": StateAggregation,
}


def make_features(name: str, n_states: int, **kwargs) -> FeatureMap:
    """Build a feature map by name.

    Args:
        name (str): A key of FEATURES, e.g. "aggregation".
        n_states (int): Number of non-terminal states.
        **kwargs: Passed to the feature map, e.g. n_groups=10 for "aggregation".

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


__all__ = ["FEATURES", "FeatureMap", "StateAggregation", "make_features"]
