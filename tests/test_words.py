"""Numbers with their nouns."""

import pytest

from omero_annotate_ai.words import are, count

pytestmark = pytest.mark.unit


def test_one_many_and_thousands():
    assert [count(n, "image") for n in (0, 1, 1234)] == [
        "0 images",
        "1 image",
        "1,234 images",
    ]
    assert are(1, "image") == "1 image is" and are(1234, "part") == "1,234 parts are"
