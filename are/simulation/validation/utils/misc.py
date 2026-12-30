# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


import string
import unicodedata

from bs4 import BeautifulSoup


def extract_text_between_tags(html_content: str, tag_name: str) -> list[str]:
    """
    Extracts and returns the text content between the last occurrence of a specified HTML tag.
    :param html_content (str): The HTML content to parse.
    :param tag_name (str): The name of the tag to search for.
    :return: list[str]: The text content of the last occurrence of the specified tag, or None if the tag is not found.
    """

    # Parse the HTML content
    soup = BeautifulSoup(html_content, "html.parser")

    # Find all occurrences of the specified tag
    tags = soup.find_all(tag_name)

    return [tag.get_text() for tag in tags]


def _is_numeric_punctuation(s: str, i: int) -> bool:
    """Whether the punctuation at index i is part of a number or a time."""
    c = s[i]
    prev = s[i - 1] if i > 0 else ""
    nxt = s[i + 1] if i + 1 < len(s) else ""
    if c == ".":
        # Decimal point, including a leading one as in .5.
        return nxt.isdecimal()
    if c == ":":
        # Time or ratio, such as 12:30.
        return prev.isdecimal() and nxt.isdecimal()
    if c == "-":
        # Negative sign. Hyphens inside dates and words are still removed.
        following = s[i + 2] if i + 2 < len(s) else ""
        starts_number = nxt.isdecimal() or (nxt == "." and following.isdecimal())
        return starts_number and not prev.isalnum()
    return False


def normalize_str(s: str) -> str:
    """
    Normalizes a string by converting it to lowercase, removing Latin accents, and removing punctuation.
    Punctuation that is part of a number or time is preserved.
    """
    # Convert to lowercase
    s = s.lower()
    # Remove Latin accents only. In other scripts, such as Japanese and
    # Devanagari, combining marks distinguish different letters and words.
    chars = []
    latin = False
    for c in unicodedata.normalize("NFD", s):
        if unicodedata.category(c) == "Mn":
            if latin:
                continue
        else:
            latin = c.isascii() and "a" <= c <= "z"
            if not latin and not c.isascii():
                latin = unicodedata.name(c, "").startswith("LATIN ")
        chars.append(c)

    # Remove punctuation, keeping signs and separators that change numeric values.
    s = "".join(chars)
    result = []
    for i, c in enumerate(s):
        if c in string.punctuation and not _is_numeric_punctuation(s, i):
            continue
        result.append(c)
    return "".join(result).strip()


def normalize_arg(arg: str | None) -> str:
    """
    Normalizes an argument by converting it to a string and removing accents and punctuation.
    """
    return normalize_str(str(arg))
