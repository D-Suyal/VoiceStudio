"""Print how the Hindi normaliser reads numbers (manual test, Track 1.1).

Run from the repo root:  uv run python docs/lingo/manual-tests/numbers.py
Writes numbers-result.txt next to this file (UTF-8, open it in VS Code).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from services.text_normalization import normalize_text  # noqa: E402

CASES = [
    "आज 5 बच्चे आए।",
    "कुल 1,25,000 रुपये लगे।",
    "इसकी कीमत ₹250.50 है।",
    "क्लास 4:30 बजे खत्म होगी।",
    "मीटिंग 10:15 पर है।",
    "परीक्षा 15/08/2026 को है।",
    "तुम्हें 95% अंक मिले।",
    "वह 1ला आया और मैं 2रा।",
    "भारत की आबादी 1,40,00,00,000 है।",
    "π का मान 3.14 है।",
    "आज हम 3 examples देखेंगे।",
]

out = Path(__file__).with_name("numbers-result.txt")
lines = [f"{case}\n  -> {normalize_text(case, 'hi')}\n" for case in CASES]
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out}")
