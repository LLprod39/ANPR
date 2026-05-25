from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


CHAR_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "B": "8",
    "I": "1",
    "J": "1",
    "L": "1",
    "S": "5",
    "Z": "2",
    "A": "4",
    "T": "7",
    "Y": "7",
    "G": "6",
}

DIGIT_TO_CHAR = {
    "0": "O",
    "8": "B",
    "1": "I",
    "5": "S",
    "2": "Z",
    "4": "A",
    "7": "T",
    "6": "G",
}

VALID_KZ_REGIONS = {f"{i:02d}" for i in range(1, 21)}


@dataclass(frozen=True)
class PlateTemplate:
    name: str
    mask: str
    regex: re.Pattern[str]
    groups: tuple[int, ...]

    def format(self, plate: str) -> str:
        parts: list[str] = []
        offset = 0
        for length in self.groups:
            parts.append(plate[offset : offset + length])
            offset += length
        return " ".join(parts)


@dataclass(frozen=True)
class PlateParseResult:
    plate: str | None
    formatted_plate: str | None
    plate_type: str | None
    valid: bool
    corrected: bool
    corrections: int
    confidence: float
    reason: str | None = None


TEMPLATES: tuple[PlateTemplate, ...] = (
    PlateTemplate("civil", "DDDLLLDD", re.compile(r"^\d{3}[A-Z]{3}\d{2}$"), (3, 3, 2)),
    PlateTemplate("trailer", "DDDDLLDD", re.compile(r"^\d{4}[A-Z]{2}\d{2}$"), (4, 2, 2)),
    PlateTemplate("legal", "DDDLLDD", re.compile(r"^\d{3}[A-Z]{2}\d{2}$"), (3, 2, 2)),
    PlateTemplate("motorcycle", "DDLLDD", re.compile(r"^\d{2}[A-Z]{2}\d{2}$"), (2, 2, 2)),
)

DIPLOMATIC_REGEX = re.compile(r"^(?:D|T|CMD|HC|UN)\d{3,4}\d{2}$")


def normalize_plate_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _match_direct(value: str) -> tuple[PlateTemplate | None, str | None]:
    for template in TEMPLATES:
        if template.regex.fullmatch(value):
            return template, template.format(value)
    if DIPLOMATIC_REGEX.fullmatch(value):
        return None, _format_diplomatic(value)
    return None, None


def _format_diplomatic(value: str) -> str:
    for prefix in ("CMD", "UN", "HC", "D", "T"):
        if value.startswith(prefix):
            rest = value[len(prefix) :]
            return f"{prefix} {rest[:-2]} {rest[-2:]}"
    return value


def _correct_for_mask(value: str, mask: str) -> tuple[str, int] | None:
    if len(value) != len(mask):
        return None

    corrected: list[str] = []
    corrections = 0
    for char, expected in zip(value, mask):
        if expected == "D":
            if char.isdigit():
                corrected.append(char)
            elif char in CHAR_TO_DIGIT:
                corrected.append(CHAR_TO_DIGIT[char])
                corrections += 1
            else:
                return None
        elif expected == "L":
            if char.isalpha():
                corrected.append(char)
            elif char in DIGIT_TO_CHAR:
                corrected.append(DIGIT_TO_CHAR[char])
                corrections += 1
            else:
                return None
        else:
            return None

    return "".join(corrected), corrections


def _candidate_templates(value: str) -> Iterable[PlateTemplate]:
    return (template for template in TEMPLATES if len(template.mask) == len(value))


def _parse_exact_candidate(
    value: str,
    base_confidence: float,
    correction_penalty: float,
    removed_chars: int = 0,
) -> PlateParseResult | None:
    direct_template, formatted = _match_direct(value)
    if formatted:
        # Enforce strict validation of the 2-digit region code (last 2 digits)
        region = value[-2:]
        if region not in VALID_KZ_REGIONS:
            return None

        plate_type = direct_template.name if direct_template else "diplomatic"
        return PlateParseResult(
            value,
            formatted,
            plate_type,
            True,
            removed_chars > 0,
            removed_chars,
            max(0.0, min(1.0, base_confidence)),
        )

    for template in _candidate_templates(value):
        corrected = _correct_for_mask(value, template.mask)
        if not corrected:
            continue
        corrected_value, corrections = corrected

        # Enforce strict validation of the 2-digit region code (last 2 digits)
        region = corrected_value[-2:]
        if region not in VALID_KZ_REGIONS:
            continue

        if template.regex.fullmatch(corrected_value):
            total_corrections = corrections + removed_chars
            confidence = base_confidence * (correction_penalty**corrections)
            return PlateParseResult(
                corrected_value,
                template.format(corrected_value),
                template.name,
                True,
                total_corrections > 0,
                total_corrections,
                max(0.0, min(1.0, confidence)),
            )

    return None


def _substring_candidates(value: str) -> Iterable[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    lengths = sorted({len(template.mask) for template in TEMPLATES}, reverse=True)
    for length in lengths:
        if len(value) < length:
            continue
        for start in range(0, len(value) - length + 1):
            candidate = value[start : start + length]
            removed = len(value) - length
            key = (candidate, removed)
            if key not in seen:
                seen.add(key)
                yield candidate, removed

        if len(value) < length + 1:
            continue
        for start in range(0, len(value) - length):
            window = value[start : start + length + 1]
            drop_indices = sorted(
                range(len(window)),
                key=lambda index: 0 if window[index] in {"I", "J"} else 1,
            )
            for drop_index in drop_indices:
                candidate = window[:drop_index] + window[drop_index + 1 :]
                removed = len(value) - length
                key = (candidate, removed)
                if key not in seen:
                    seen.add(key)
                    yield candidate, removed


def postprocess_plate(
    raw_text: str | None,
    ocr_confidence: float,
    detector_confidence: float = 1.0,
    correction_penalty: float = 0.92,
) -> PlateParseResult:
    normalized = normalize_plate_text(raw_text)
    
    # Strip leading KZ country prefix if present
    if normalized.startswith("KZ") and len(normalized) > 2:
        normalized = normalized[2:]
        
    base_confidence = max(0.0, min(1.0, ocr_confidence * detector_confidence))

    if not normalized:
        return PlateParseResult(None, None, None, False, False, 0, 0.0, "empty_ocr_result")

    parsed = _parse_exact_candidate(normalized, base_confidence, correction_penalty)
    if parsed:
        return parsed

    parsed_candidates = [
        parsed
        for candidate, removed in _substring_candidates(normalized)
        if (parsed := _parse_exact_candidate(candidate, base_confidence, correction_penalty, removed))
    ]
    if parsed_candidates:
        # Tie-breaker key:
        # 1. Highest confidence (-confidence)
        # 2. Fewest corrections (corrections)
        # 3. Prefer smaller/more populous region codes like Astana '01' or Almaty '02' (region_val)
        sort_key = lambda x: (
            -x.confidence,
            x.corrections,
            int(x.plate[-2:]) if (x.plate and x.plate[-2:].isdigit()) else 99
        )
        return sorted(parsed_candidates, key=sort_key)[0]

    return PlateParseResult(None, None, None, False, False, 0, 0.0, "invalid_plate_format")
