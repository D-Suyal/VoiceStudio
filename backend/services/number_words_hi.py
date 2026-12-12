"""Hindi (hi) number verbalization, a native backend for text_normalization.

``num2words`` has no Hindi locale, so Hindi and Hinglish text used to reach the
engine with raw digits, which engines read in English or garble. This module
writes numbers the way a Hindi speaker says them, in Devanagari:

  * 0–99 are irregular (55 = पचपन, 56 = छप्पन, 49 = उनचास, 99 = निन्यानवे), so
    they come from a full 100-entry table;
  * Indian grouping: सौ (10^2), हज़ार (10^3), लाख (10^5), करोड़ (10^7); past 99
    करोड़ the crore count is itself read as a number (1,40,00,00,000 → एक सौ
    चालीस करोड़), as Indian speech does, up to 99,99,999 करोड़;
  * 1100–1999 are read in hundreds, as years and amounts are spoken:
    1947 → उन्नीस सौ सैंतालीस, 1500 → पंद्रह सौ. 2000 and up use हज़ार.

Besides the shared integer, decimal and percent passes, :func:`rewrite_special`
reads the forms that need context, before those passes run:

  * money: ₹1,250.50 → बारह सौ पचास रुपये पचास पैसे; Rs. 500 / INR 20 (one rupee is
    रुपया), with a following लाख/करोड़/हज़ार kept before the unit;
  * clock times: 3:00 → तीन बजे, 3:15 → सवा तीन बजे, 3:30 → साढ़े तीन बजे,
    1:30 → डेढ़ बजे, 2:30 → ढाई बजे, 3:45 → पौने चार बजे, else
    "<घंटा> बजकर <मिनट> मिनट". Before पर the बजे is left out (10:15 पर →
    सवा दस पर), since "सवा दस बजे पर" is not how it is said;
  * dates written DD/MM/YYYY (also with - or .): 15/08/1947 →
    पंद्रह अगस्त उन्नीस सौ सैंतालीस;
  * ordinals with a Hindi suffix: 1ला/1ली/1ले, 5वाँ/5वीं/5वें → पहला/पहली/पहले,
    पाँचवाँ/पाँचवीं/पाँचवें;
  * comma-grouped numbers, Indian (1,50,000) or international (150,000), and
    plain 7–9 digit integers, which the shared integer pass leaves alone.

Latin-script (English) words around the numbers are never touched, so mixed
Hinglish text keeps its English words. Output contains no ASCII digits, so a
second normalization pass is a no-op. Pure Python, no dependencies.
"""

from __future__ import annotations

import re

# ── Tables ───────────────────────────────────────────────────────────────────

_BELOW_HUNDRED = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",                      # 0-9
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",      # 10-19
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",  # 20-29
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",  # 30-39
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",  # 40-49
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",  # 50-59
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",  # 60-69
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",  # 70-79
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",  # 80-89
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",  # 90-99
]
assert len(_BELOW_HUNDRED) == 100

HUNDRED = "सौ"
THOUSAND = "हज़ार"
LAKH = "लाख"
CRORE = "करोड़"
DECIMAL_WORD = "दशमलव"
PERCENT_WORD = "प्रतिशत"
RUPEE = "रुपया"
RUPEES = "रुपये"
PAISE = "पैसे"
O_CLOCK = "बजे"

MAX_CARDINAL = 999_999_999_999_999

_MONTHS = (
    "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
    "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर",
)

# Ordinals 1-4 and 6 have their own stems; the ending agrees with the noun.
_ORDINAL_STEMS = {1: "पहल", 2: "दूसर", 3: "तीसर", 4: "चौथ", 6: "छठ"}


# ── Building blocks ──────────────────────────────────────────────────────────

def _below_thousand(n: int) -> str:
    if n < 100:
        return _BELOW_HUNDRED[n]
    hundreds, rest = divmod(n, 100)
    head = f"{_BELOW_HUNDRED[hundreds]} {HUNDRED}"
    return f"{head} {_BELOW_HUNDRED[rest]}" if rest else head


# ── Public API used by text_normalization ────────────────────────────────────

def cardinal(n: int) -> str:
    if type(n) is not int:
        raise TypeError("Hindi cardinal values must be plain integers")
    if not 0 <= n <= MAX_CARDINAL:
        raise ValueError(f"Hindi cardinal values must be between 0 and {MAX_CARDINAL}")
    if n < 1000:
        return _below_thousand(n)
    if 1100 <= n <= 1999:
        hundreds, remainder = divmod(n, 100)
        parts = [_BELOW_HUNDRED[hundreds], HUNDRED]
        if remainder:
            parts.append(_BELOW_HUNDRED[remainder])
        return " ".join(parts)

    crores, rest = divmod(n, 10_000_000)
    lakhs, rest = divmod(rest, 100_000)
    thousands, units = divmod(rest, 1000)
    parts = []
    if crores:
        parts.append(f"{cardinal(crores)} {CRORE}")
    if lakhs:
        parts.append(f"{_BELOW_HUNDRED[lakhs]} {LAKH}")
    if thousands:
        parts.append(f"{_BELOW_HUNDRED[thousands]} {THOUSAND}")
    if units:
        parts.append(_below_thousand(units))
    return " ".join(parts)


def decimal(int_part: int, frac_digits: str) -> str:
    digit_words = (_BELOW_HUNDRED[int(digit)] for digit in frac_digits)
    return " ".join((cardinal(int_part), DECIMAL_WORD, *digit_words))


def percent(raw: str) -> str:
    if "." in raw:
        left, right = raw.split(".", 1)
        number = decimal(int(left), right)
    else:
        number = cardinal(int(raw))
    return f"{number} {PERCENT_WORD}"


def ordinal(n: int, ending: str) -> str:
    """``ending`` is the agreement vowel: "ा" (masc.), "े" (obl./pl.), "ी" (fem.)."""
    stem = _ORDINAL_STEMS.get(n)
    if stem:
        return stem + ending
    tail = {"ा": "वाँ", "े": "वें", "ी": "वीं"}[ending]
    return cardinal(n) + tail


def money(rupees: int, paise: int = 0) -> str:
    parts = []
    if rupees or not paise:
        parts.append(f"{cardinal(rupees)} {RUPEE if rupees == 1 else RUPEES}")
    if paise:
        parts.append(f"{cardinal(paise)} {PAISE}")
    return " ".join(parts)


def scaled_money(rupees: int, frac_digits: str, scale: str) -> str:
    """₹1.5 लाख → एक दशमलव पाँच लाख रुपये: the fraction belongs to the scale."""
    amount = decimal(rupees, frac_digits) if frac_digits else cardinal(rupees)
    return f"{amount} {scale} {RUPEES}"


def clock(hour: int, minute: int) -> str:
    """Spoken clock time; 24-hour input is read on the 12-hour clock."""
    h12 = hour % 12 or 12
    if minute == 0:
        return f"{cardinal(h12)} {O_CLOCK}"
    if minute == 15:
        return f"सवा {cardinal(h12)} {O_CLOCK}"
    if minute == 30:
        if h12 == 1:
            return f"डेढ़ {O_CLOCK}"
        if h12 == 2:
            return f"ढाई {O_CLOCK}"
        return f"साढ़े {cardinal(h12)} {O_CLOCK}"
    if minute == 45:
        return f"पौने {cardinal(h12 % 12 + 1)} {O_CLOCK}"
    return f"{cardinal(h12)} बजकर {cardinal(minute)} मिनट"


def date(day: int, month: int, year: int) -> str:
    if not (1 <= day <= 31 and 1 <= month <= 12):
        raise ValueError("not a calendar date")
    return f"{cardinal(day)} {_MONTHS[month - 1]} {cardinal(year)}"


# ── Context-dependent forms (run before the shared passes) ──────────────────

# Same edges as the shared rules: not glued to a word, sign or another number.
_START = r"(?<![\w.,:/$%+\-₹])"
_END = r"(?![\w:/%+\-])(?![.,]\d)"
_GROUPED = r"\d{1,3}(?:,\d{2,3})+"
_AMOUNT = rf"(?P<int>{_GROUPED}|\d{{1,9}})(?:\.(?P<frac>\d{{1,2}}))?"
_SCALES = {"लाख": LAKH, "lakh": LAKH, "करोड़": CRORE, "crore": CRORE, "हज़ार": THOUSAND, "हजार": THOUSAND}

_MONEY_RE = re.compile(
    r"(?<![\w.,])(?:₹|\bRs\.?|\bINR)\s?" + _AMOUNT + r"(?![\w:/%+\-])(?![.,]\d)"
    r"(?:\s(?P<scale>लाख|करोड़|हज़ार|हजार|(?i:lakh|crore))(?![^\W\d_]))?"
    r"(?:\s(?:रुपये|रुपए|रुपया|(?i:rupees?))(?![^\W\d_]))?"
)
_TIME_RE = re.compile(
    _START + r"([01]?\d|2[0-3]):([0-5]\d)(?!:\d)" + _END + r"(?P<baje>\s?बजे(?![^\W\d_]))?"
)
_BEFORE_PAR = re.compile(r"\s+पर(?![^\W\d_])")
_DATE_RE = re.compile(_START + r"(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})" + _END)
_ORDINAL_RE = re.compile(
    r"(?<![\w.,:/$%+\-])(\d{1,4})"
    r"(?P<suffix>वाँ|वां|वा|वें|वे|वीं|वी|ला|ले|ली|रा|रे|री|था|थे|थी|ठा|ठे|ठी)"
    r"(?!\w)(?![\u0900-\u0903\u093a-\u094f])"
)
_GROUPED_RE = re.compile(_START + rf"({_GROUPED})(?:\.(\d{{1,6}}))?" + _END)
_LONG_INT_RE = re.compile(_START + r"(?!0\d)(\d{7,9})" + _END)


def _plain_int(raw: str) -> int:
    """Validate Indian (1,50,000) or international (150,000) grouping."""
    groups = raw.split(",")
    indian = len(groups[-1]) == 3 and all(len(g) == 2 for g in groups[1:-1])
    western = all(len(g) == 3 for g in groups[1:])
    if not (indian or western) or len(groups[0]) > 3 or groups[0].startswith("0"):
        raise ValueError("not a grouped number")
    return int("".join(groups))


def _amount(match: re.Match) -> int:
    raw = match.group("int")
    return _plain_int(raw) if "," in raw else int(raw)


def _ending(suffix: str) -> str:
    if "े" in suffix:
        return "े"
    if "ी" in suffix:
        return "ी"
    return "ा"


def _sub(pattern: re.Pattern, speak, text: str) -> str:
    def one(m: re.Match) -> str:
        try:
            return speak(m)
        except (ValueError, KeyError, IndexError):
            return m.group(0)

    return pattern.sub(one, text)


def rewrite_special(text: str) -> str:
    """Money, clock times, dates, ordinals and grouped or long numbers."""

    def speak_money(m: re.Match) -> str:
        frac = m.group("frac") or ""
        scale = m.group("scale")
        if scale:
            return scaled_money(_amount(m), frac, _SCALES[scale.lower()])
        return money(_amount(m), int(frac.ljust(2, "0")) if frac else 0)

    def speak_time(m: re.Match) -> str:
        spoken = clock(int(m.group(1)), int(m.group(2)))
        if not m.group("baje") and _BEFORE_PAR.match(m.string, m.end()):
            spoken = spoken.removesuffix(f" {O_CLOCK}")
        return spoken

    def speak_date(m: re.Match) -> str:
        return date(int(m.group(1)), int(m.group(3)), int(m.group(4)))

    def speak_ordinal(m: re.Match) -> str:
        suffix = m.group("suffix")
        n = int(m.group(1))
        # ला/रा/था/ठा only follow their own numbers (1ला, 3रा, 4था, 6ठा).
        if suffix[0] in "लरथठ" and _ORDINAL_STEMS.get(n, "")[-1:] != suffix[0]:
            return m.group(0)
        return ordinal(n, _ending(suffix))

    def speak_grouped(m: re.Match) -> str:
        whole = _plain_int(m.group(1))
        return decimal(whole, m.group(2)) if m.group(2) else cardinal(whole)

    text = _sub(_MONEY_RE, speak_money, text)
    text = _sub(_DATE_RE, speak_date, text)
    text = _sub(_TIME_RE, speak_time, text)
    text = _sub(_ORDINAL_RE, speak_ordinal, text)
    text = _sub(_GROUPED_RE, speak_grouped, text)
    return _sub(_LONG_INT_RE, lambda m: cardinal(int(m.group(1))), text)
