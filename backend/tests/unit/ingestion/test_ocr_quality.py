from app.ingestion.ocr.quality import find_suspicious_numbers


def test_flags_broken_decimal():
    assert find_suspicious_numbers("| Cold storage | per pallet day | 2./5 |") == ["2./5"]


def test_clean_numbers_are_not_flagged():
    assert find_suspicious_numbers("4.90 and 38.00 EUR, 1,200.50, 6 percent, 12.5%") == []


def test_distinct_in_order():
    assert find_suspicious_numbers("a 2./5 b 7,;3 c 2./5") == ["2./5", "7,;3"]
