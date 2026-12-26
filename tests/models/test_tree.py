"""RigidTree: chains that branch, against serial chains and the model contract."""

import numpy as np
import pytest

from virtualmodelcontrol.models import RigidTree, SerialChain, evaluate_frame, from_dict
from virtualmodelcontrol.testing import check_model
from virtualmodelcontrol.viz.draw import skeleton

rng = np.random.default_rng(3)
Y, Z = [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def two_fingers():
    """A turning palm (joint 1) with a finger of two joints (2, 3) and one of one joint (4)."""
    return RigidTree(
        ["revolute", "revolute", "revolute", "prismatic"],
        axes=[Z, Y, Y, Z],
        points=[[0, 0, 0], [0.1, 0, 0.2], [0.1, 0, 0.3], [-0.1, 0, 0.2]],
        sites={"base": (0, [0, 0, 0]), "a": (3, [0.1, 0, 0.4]), "b": (4, [-0.1, 0, 0.35])},
        parents=[0, 1, 2, 1],
        joint_names=["palm", "a1", "a2", "b1"],
    )


def test_each_branch_moves_as_a_serial_chain():
    tree = two_fingers()
    a = SerialChain(
        ["revolute"] * 3,
        axes=[Z, Y, Y],
        points=[[0, 0, 0], [0.1, 0, 0.2], [0.1, 0, 0.3]],
        sites={"a": (3, [0.1, 0, 0.4])},
    )
    b = SerialChain(
        ["revolute", "prismatic"],
        axes=[Z, Z],
        points=[[0, 0, 0], [-0.1, 0, 0.2]],
        sites={"b": (2, [-0.1, 0, 0.35])},
    )
    for q in rng.uniform(-2, 2, (10, 4)):
        for site, chain, own in (("a", a, [0, 1, 2]), ("b", b, [0, 3])):
            for mine, reference in zip(
                evaluate_frame(tree, q, site), evaluate_frame(chain, q[own], site), strict=True
            ):
                np.testing.assert_allclose(mine, reference, atol=1e-14)


def test_a_tree_keeps_the_model_contract_and_its_names():
    tree = two_fingers()
    check_model(tree)
    again = from_dict(tree.to_dict())
    assert isinstance(again, RigidTree)
    assert again.parents == [0, 1, 2, 1]
    assert again.joint_index("b1") == 3
    with pytest.raises(KeyError, match="unknown joint 'thumb'"):
        tree.joint_index("thumb")


def test_a_tree_is_drawn_branch_by_branch():
    tree = two_fingers()
    assert tree.branches() == [[1, 2, 3], [1, 4]]
    base, a, b = skeleton(tree, np.zeros(4))
    np.testing.assert_allclose(base, [[0, 0, 0], [0, 0, 0]], atol=1e-15)
    np.testing.assert_allclose(a[1:], [[0.1, 0, 0.2], [0.1, 0, 0.3], [0.1, 0, 0.4]], atol=1e-15)
    # the second branch starts at the palm, which the first has drawn
    np.testing.assert_allclose(b, [[0, 0, 0], [-0.1, 0, 0.2], [-0.1, 0, 0.35]], atol=1e-15)


@pytest.mark.parametrize("parents", [[0, 1, 2], [0, 2, 1, 1], [0, 1, 2, -1]])
def test_parents_come_first_one_per_joint(parents):
    with pytest.raises(ValueError, match="parent"):
        RigidTree(["revolute"] * 4, [Z] * 4, [[0, 0, 0]] * 4, {}, parents)
