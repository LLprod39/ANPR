from app.postprocess import normalize_plate_text, postprocess_plate


def test_normalize_plate_text_removes_noise():
    assert normalize_plate_text(" 123-abc.01 ") == "123ABC01"


def test_civil_plate_direct_match():
    result = postprocess_plate("123 ABC 01", ocr_confidence=0.95)
    assert result.valid
    assert result.plate == "123ABC01"
    assert result.formatted_plate == "123 ABC 01"
    assert not result.corrected


def test_masked_ocr_correction_for_digit_position():
    result = postprocess_plate("12OABC01", ocr_confidence=0.9)
    assert result.valid
    assert result.plate == "120ABC01"
    assert result.corrected
    assert result.corrections == 1


def test_motorcycle_plate_supported():
    result = postprocess_plate("12 AB 01", ocr_confidence=0.9)
    assert result.valid
    assert result.plate_type == "motorcycle"
    assert result.formatted_plate == "12 AB 01"


def test_invalid_plate_rejected():
    result = postprocess_plate("HELLO", ocr_confidence=0.9)
    assert not result.valid
    assert result.reason == "invalid_plate_format"


def test_kz_prefix_is_ignored():
    result = postprocess_plate("KZ143ABA12", ocr_confidence=0.99)
    assert result.valid
    assert result.plate == "143ABA12"


def test_extra_separator_character_can_be_removed():
    result = postprocess_plate("429HUAI12", ocr_confidence=0.97)
    assert result.valid
    assert result.plate == "429HUA12"


def test_new_character_substitutions_g_4_7():
    # Test 4 -> A in letter position
    result1 = postprocess_plate("429HU412", ocr_confidence=0.95)
    assert result1.valid
    assert result1.plate == "429HUA12"

    # Test 7 -> T in letter position
    result2 = postprocess_plate("798AG703", ocr_confidence=0.95)
    assert result2.valid
    assert result2.plate == "798AGT03"

    # Test 6 -> G in letter position
    result3 = postprocess_plate("798A6T03", ocr_confidence=0.95)
    assert result3.valid
    assert result3.plate == "798AGT03"


def test_region_code_validation():
    # Region 21 does not exist in KZ, so it should be rejected
    result1 = postprocess_plate("123ABC21", ocr_confidence=0.95)
    assert not result1.valid
    assert result1.reason == "invalid_plate_format"

    # Region OI gets corrected to 01, which is valid, so it should pass
    result2 = postprocess_plate("123ABCOI", ocr_confidence=0.95)
    assert result2.valid
    assert result2.plate == "123ABC01"


def test_skew_deskew_logic():
    import numpy as np
    import cv2
    from app.pipeline import deskew_plate_crop

    # Test with empty crop
    assert deskew_plate_crop(np.zeros((0, 0, 3), dtype=np.uint8)) is None

    # Create a dummy image with tilted rectangle (simulating a skewed plate)
    img = np.full((100, 300, 3), 255, dtype=np.uint8)
    # Draw a black rectangle tilted at 5 degrees
    center = (150, 50)
    size = (60, 200)
    rect = (center, size, 5.0)
    box = cv2.boxPoints(rect)
    box = np.int32(box)
    cv2.drawContours(img, [box], 0, (0, 0, 0), -1)

    # Running deskewing
    rotated = deskew_plate_crop(img)
    # Since there's a 5 degree skew, it should detect and return a rotated image
    assert rotated is not None
    assert rotated.shape == img.shape
