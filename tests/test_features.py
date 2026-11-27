import numpy as np
import pytest

from features import FEATURES, FeatureMap, StateAggregation, make_features


def test_aggregation_puts_100_states_in_each_group():
    f = StateAggregation(1000, 10)
    assert f.num_features == 10
    for state, group in [(1, 0), (100, 0), (101, 1), (500, 4), (501, 5), (1000, 9)]:
        assert f.group(state) == group
        np.testing.assert_array_equal(f(state), np.eye(10)[group])


def test_uneven_split_is_contiguous_and_balanced():
    f = StateAggregation(10, 3)
    groups = [f.group(s) for s in range(1, 11)]
    assert groups == sorted(groups)  # contiguous: group index never decreases
    sizes = np.bincount(groups)
    assert len(sizes) == 3 and sizes.max() - sizes.min() <= 1
    np.testing.assert_array_equal(f.matrix().sum(axis=1), 1)  # every state in exactly one group


def test_one_group_per_state_is_tabular():
    np.testing.assert_array_equal(StateAggregation(5, 5).matrix(), np.eye(5))


def test_invalid_states_and_group_counts_raise():
    f = StateAggregation(1000, 10)
    for state in (0, 1001):  # terminal states have no features
        with pytest.raises(ValueError):
            f(state)
    for n_groups in (0, 1001):
        with pytest.raises(ValueError):
            StateAggregation(1000, n_groups)


def test_feature_map_is_abstract():
    with pytest.raises(TypeError):
        FeatureMap(10)


def test_matrix_rows_match_and_feature_rows_are_read_only():
    f = StateAggregation(1000, 10)
    m = f.matrix()
    assert m.shape == (1000, 10)
    np.testing.assert_array_equal(m[499], f(500))
    np.testing.assert_array_equal(f.matrix([1, 1000]), [f(1), f(1000)])

    m[:] = 0  # matrix() returns a copy
    assert f(1)[0] == 1
    with pytest.raises(ValueError):
        f(1)[0] = 5  # rows returned by f(state) can't be modified


def test_make_features_by_name():
    f = make_features("aggregation", 1000, n_groups=20)
    assert isinstance(f, StateAggregation) and f.num_features == 20
    assert set(FEATURES) == {"aggregation"}
    with pytest.raises(ValueError):
        make_features("unknown", 1000)
