"""Numbers with their nouns, the same everywhere a person reads them."""


def count(n: int, noun: str) -> str:
    """'1 image', '1,234 images'."""
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def are(n: int, noun: str) -> str:
    """'1 image is', '1,234 images are'."""
    return f"{count(n, noun)} {'is' if n == 1 else 'are'}"
