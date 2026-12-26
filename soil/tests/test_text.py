"""Words around numbers, and settings as users type them."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import community as c  # noqa: E402
from community import options, text  # noqa: E402


def test_p_values_as_papers_print_them():
    assert [text.p(v) for v in (0.0004, 0.0123, 0.05, 0.342, float("nan"))] == [
        "p < 0.001",
        "p = 0.012",
        "p = 0.050",
        "p = 0.34",
        "p = NA",
    ]


def test_names_with_spaces_stay_one_name_and_long_lists_are_cut():
    assert text.names(["林地", "草地 2"]) == "林地、“草地 2”"
    assert text.names(["a b", "c"], zh=False) == '"a b", c'
    assert (
        text.some(list("abcde"), 3) == "a、b、c 等 5 个"
        and text.some(list("abcde"), 3, zh=False) == "a, b, c and 2 more"
    )


@pytest.mark.parametrize("value", ["ten", 2.5, True, 0, None, 2000])
def test_a_setting_that_is_no_whole_number_in_range(value):
    with pytest.raises(c.TableError, match="setting top must be"):
        options.whole({"top": value}, "top", 1, 1000)


def test_good_settings_pass():
    settings = {"top": 10, "share": 0.5, "way": "both", "group": 3, "block": None}
    assert options.whole(settings, "top") == 10 and options.number(settings, "share", 0, 1) == 0.5
    assert options.choice(settings, "way", ["one", "both"]) == "both"
    assert options.column(settings, "group") == "3" and options.column(settings, "block") is None
    with pytest.raises(c.TableError, match="must be one of one, two"):
        options.choice(settings, "way", ["one", "two"])
    with pytest.raises(c.TableError, match="between 1 and 2"):
        options.number(settings, "share", 1, 2)
