"""Hindi / Hinglish number reading (services.number_words_hi via normalize_text)."""

from __future__ import annotations

import re

import pytest

from services import number_words_hi as hi
from services.text_normalization import normalize_text


def _hi(text: str) -> str:
    return normalize_text(text, "hi")


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "शून्य"),
        (5, "पाँच"),
        (49, "उनचास"),
        (55, "पचपन"),
        (99, "निन्यानवे"),
        (100, "एक सौ"),
        (150, "एक सौ पचास"),
        (1000, "एक हज़ार"),
        (1500, "पंद्रह सौ"),
        (1947, "उन्नीस सौ सैंतालीस"),
        (2026, "दो हज़ार छब्बीस"),
        (150000, "एक लाख पचास हज़ार"),
        (12500000, "एक करोड़ पच्चीस लाख"),
        (999999999, "निन्यानवे करोड़ निन्यानवे लाख निन्यानवे हज़ार नौ सौ निन्यानवे"),
        (1_400_000_000, "एक सौ चालीस करोड़"),
        (11_000_000_000, "ग्यारह सौ करोड़"),
        (25_000_000_000_000, "पच्चीस लाख करोड़"),
    ],
)
def test_cardinals_use_indian_grouping(n, words):
    assert hi.cardinal(n) == words


def test_cardinal_rejects_out_of_range():
    with pytest.raises(ValueError):
        hi.cardinal(1_000_000_000_000_000)  # past 99,99,999 crore
    with pytest.raises(ValueError):
        hi.cardinal(-1)


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("कुल 25 छात्र हैं", "कुल पच्चीस छात्र हैं"),
        ("सन 1947 में", "सन उन्नीस सौ सैंतालीस में"),
        ("50% marks", "पचास प्रतिशत marks"),
        ("value 3.5 है", "value तीन दशमलव पाँच है"),
        ("₹1,250.50 दीजिए", "बारह सौ पचास रुपये पचास पैसे दीजिए"),
        ("Rs. 500 only", "पाँच सौ रुपये only"),
        ("₹1 का सिक्का", "एक रुपया का सिक्का"),
        ("₹0.50", "पचास पैसे"),
        ("₹5 लाख रुपये", "पाँच लाख रुपये"),
        ("₹1.5 crore", "एक दशमलव पाँच करोड़ रुपये"),
        ("जनसंख्या 1,50,000 है", "जनसंख्या एक लाख पचास हज़ार है"),
        ("total 150,000 log", "total एक लाख पचास हज़ार log"),
        ("1234567 लोग", "बारह लाख चौंतीस हज़ार पाँच सौ सड़सठ लोग"),
        ("class 3:00 बजे", "class तीन बजे"),
        ("3:15 पर", "सवा तीन पर"),
        ("10:15 पर मिलो", "सवा दस पर मिलो"),
        ("4:10 पर", "चार बजकर दस मिनट पर"),
        ("4:30 बजे पर", "साढ़े चार बजे पर"),
        ("3:15 परसों", "सवा तीन बजे परसों"),
        ("आबादी 1,40,00,00,000 है", "आबादी एक सौ चालीस करोड़ है"),
        ("3:30 बजे आना", "साढ़े तीन बजे आना"),
        ("1:30", "डेढ़ बजे"),
        ("14:30", "ढाई बजे"),
        ("12:45", "पौने एक बजे"),
        ("4:10", "चार बजकर दस मिनट"),
        ("15/08/1947 को", "पंद्रह अगस्त उन्नीस सौ सैंतालीस को"),
        ("26-01-2026", "छब्बीस जनवरी दो हज़ार छब्बीस"),
        ("कक्षा 5वीं", "कक्षा पाँचवीं"),
        ("1ला पाठ", "पहला पाठ"),
        ("2री कक्षा", "दूसरी कक्षा"),
        ("10वें अध्याय", "दसवें अध्याय"),
        ("6ठा", "छठा"),
    ],
)
def test_hindi_text_reads_numbers_in_hindi(text, spoken):
    assert _hi(text) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "call 9876543210",  # phone numbers keep their digits
        "1ला2",
        "2ला",  # ला belongs to 1 only
        "32/13/2026",  # not a date
        "10,20",  # a list, not a grouped number
        "v2.0",
        "MP3 file",
        "[pause 300ms]",
    ],
)
def test_ambiguous_forms_are_left_as_written(text):
    assert re.sub(r"\s+", " ", _hi(text)) == text


@pytest.mark.parametrize("name", ["Hindi", "hindi", "hi", "hi-IN", "Hinglish"])
def test_language_names_resolve_to_hindi(name):
    assert normalize_text("5 apples", name) == "पाँच apples"


def test_hinglish_keeps_english_words_and_is_idempotent():
    text = "Chapter 3 में हम 25 examples देखेंगे, fees ₹1,500 है और class 4:30 बजे है।"
    once = _hi(text)
    assert not re.search(r"\d", once)
    assert "Chapter" in once and "examples" in once
    assert _hi(once) == once


def test_markup_is_untouched():
    assert _hi("[pause 300ms] 5 मिनट") == "[pause 300ms] पाँच मिनट"
