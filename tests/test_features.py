import numpy as np
import pytest

from features import FEATURES, FeatureMap, FourierBasis, PolynomialBasis, StateAggregation, make_features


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
    assert isinstance(make_features("polynomial", 1000, order=3), PolynomialBasis)
    assert isinstance(make_features("fourier", 1000, order=3), FourierBasis)
    assert set(FEATURES) == {"aggregation", "polynomial", "fourier"}
    with pytest.raises(ValueError):
        make_features("unknown", 1000)


# --- polynomial and Fourier bases (Section 9.5) ---------------------------------


@pytest.mark.parametrize("cls", [PolynomialBasis, FourierBasis])
def test_basis_has_order_plus_one_features_and_a_bias(cls):
    f = cls(1000, order=5)
    assert f.num_features == 6
    assert f.matrix().shape == (1000, 6)
    np.testing.assert_array_equal(f.matrix()[:, 0], 1.0)  # x_0 = 1 for every state
    with pytest.raises(ValueError):
        cls(1000, order=-1)
    with pytest.raises(ValueError):
        f(0)


def test_polynomial_values():
    f = PolynomialBasis(1000, order=3)
    np.testing.assert_allclose(f(1), [1, 0, 0, 0])  # s_tilde = 0
    np.testing.assert_allclose(f(1000), [1, 1, 1, 1])  # s_tilde = 1
    s = 333 / 999  # state 334
    np.testing.assert_allclose(f(334), [1, s, s**2, s**3])


def test_fourier_values():
    f = FourierBasis(1000, order=3)
    np.testing.assert_allclose(f(1), [1, 1, 1, 1], atol=1e-12)  # cos(0)
    np.testing.assert_allclose(f(1000), [1, -1, 1, -1], atol=1e-12)  # cos(i * pi)
    s = 333 / 999
    np.testing.assert_allclose(f(334), np.cos(np.pi * s * np.arange(4)))


def test_states_are_scaled_to_the_unit_interval():
    f = PolynomialBasis(5, order=1)
    np.testing.assert_allclose(f.matrix()[:, 1], [0, 0.25, 0.5, 0.75, 1])
    assert PolynomialBasis(1, order=2).matrix().tolist() == [[1.0, 0.0, 0.0]]  # a single state maps to 0


# --- multi-dimensional bases (e.g. a maze cell's (x, y)) ----------------------------


COORDS = np.array([[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]])


@pytest.mark.parametrize("cls", [PolynomialBasis, FourierBasis])
def test_2d_basis_has_order_plus_one_squared_features(cls):
    f = cls(3, order=4, coords=COORDS)
    assert f.num_features == 25 and f.dims == 2
    np.testing.assert_allclose(f.matrix()[:, 0], 1.0)  # c = (0, 0) is the bias


def test_2d_polynomial_values():
    f = PolynomialBasis(3, order=1, coords=COORDS)  # c = (0,0), (0,1), (1,0), (1,1)
    np.testing.assert_allclose(f(2), [1, 0.25, 0.5, 0.125])


def test_2d_fourier_values():
    f = FourierBasis(3, order=2, coords=COORDS)
    c = np.array([(i, j) for i in range(3) for j in range(3)])
    np.testing.assert_allclose(f(2), np.cos(np.pi * c @ [0.5, 0.25]))
    np.testing.assert_allclose(f(3), np.cos(np.pi * c.sum(axis=1)), atol=1e-12)


def test_1d_coords_match_the_default():
    coords = np.arange(5) / 4
    for cls in (PolynomialBasis, FourierBasis):
        np.testing.assert_allclose(cls(5, order=3, coords=coords).matrix(), cls(5, order=3).matrix())


def test_bad_coords_raise():
    with pytest.raises(ValueError):
        FourierBasis(3, order=1, coords=np.zeros((4, 2)))  # wrong number of states
    with pytest.raises(ValueError):
        PolynomialBasis(3, order=1, coords=COORDS * 2)  # outside [0, 1]


def test_labels():
    assert StateAggregation(1000, 10).label == "state aggregation (10 groups)"
    assert PolynomialBasis(1000, 5).label == "polynomial basis (order 5)"
    assert FourierBasis(1000, 20).label == "Fourier basis (order 20)"
