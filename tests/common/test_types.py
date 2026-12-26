import pytest

from rootbot.common.types import BoardPoint, OrderCard, Suit, craft_cost_in_deck


def test_distance_to():
    assert BoardPoint(0, 0).distance_to(BoardPoint(3, 4)) == 5.0


@pytest.mark.parametrize(
    ("suit", "craft_cost", "match"),
    [(Suit.ANY, (), "card suit"), (Suit.FOX, (Suit.BIRD,), "craft cost")],
)
def test_invalid_order_card(suit, craft_cost, match):
    with pytest.raises(ValueError, match=match):
        OrderCard(suit, craft_cost)


F, R, M, ANY = Suit.FOX, Suit.RABBIT, Suit.MOUSE, Suit.ANY


@pytest.mark.parametrize("cost", [(), (F,), (M, M), (R, R, R), (F, R, M), (M, F, R), (ANY,) * 4])
def test_craft_cost_in_deck(cost):
    assert craft_cost_in_deck(cost)
    OrderCard(Suit.BIRD, cost)


@pytest.mark.parametrize(
    "cost", [(ANY,), (F, ANY), (F, F, M), (R,) * 4, (ANY,) * 3, (F, R), (F, R, M, ANY)]
)
def test_craft_cost_not_in_deck(cost):
    assert not craft_cost_in_deck(cost)
    with pytest.raises(ValueError, match="no card in the deck"):
        OrderCard(Suit.FOX, cost)
