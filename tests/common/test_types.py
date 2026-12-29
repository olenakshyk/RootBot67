import pytest

from rootbot.common.types import BoardPoint, OrderCard, Suit


def test_distance_to():
    assert BoardPoint(0, 0).distance_to(BoardPoint(3, 4)) == 5.0


@pytest.mark.parametrize(
    ("suit", "craft_cost", "match"),
    [(Suit.ANY, (), "card suit"), (Suit.FOX, (Suit.BIRD,), "craft cost")],
)
def test_invalid_order_card(suit, craft_cost, match):
    with pytest.raises(ValueError, match=match):
        OrderCard(suit, craft_cost)
