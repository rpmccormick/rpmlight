from rpmlight.atmosphere import (
    MAX_PHOTO_DELAY_S,
    MIN_PHOTO_DELAY_S,
    choose_photo_plan,
    decode_cast_message_body,
    delay_s_to_slider_pct,
    encode_cast_message,
    extract_photo_id,
    has_curatable_speech,
    is_allowed_personal_album_url,
    is_dismiss_photo_cue,
    is_meta_app_complaint,
    is_rejected_curate_topic,
    is_same_subject,
    parse_google_photos_album_html,
    slider_pct_to_delay_s,
)


def test_atmosphere_slider_curve_and_roundtrip() -> None:
    assert slider_pct_to_delay_s(1) == 20.0
    assert slider_pct_to_delay_s(50) == 12.5
    assert slider_pct_to_delay_s(100) == 5.0
    assert delay_s_to_slider_pct(20.0) == 1
    assert delay_s_to_slider_pct(12.5) == 50
    assert delay_s_to_slider_pct(5.0) == 100


def test_director_v3_subject_shift_one_photo_default_and_dwell_bounds() -> None:
    assert extract_photo_id(
        "https://images.pexels.com/photos/17421932/pexels-photo-17421932.jpeg?auto=compress"
    ) == "pexels:17421932"
    # True elaborations on the same specific subject stay merged
    assert is_same_subject("deer", "two cute baby deer", "deer", "baby deer eating leaves") is True
    assert is_same_subject("observatory", "griffith observatory", "observatory", "griffith observatory dome night") is True
    # Distinct subjects sharing only a generic head noun MUST cut immediately!
    assert is_same_subject("football", "texas longhorns football", "football", "notre dame fighting irish football") is False
    assert is_same_subject("balloon", "huge thanksgiving parade balloons", "balloon", "colorful hot air balloon") is False
    assert is_same_subject("deer", "two cute baby deer", "oven", "modern electric kitchen oven") is False

    # Every initial spoken subject starts at 1 photo (earned 2nd/3rd angles only on continued same-subject chat)
    angles_hi, dwell_hi = choose_photo_plan(score=10.0, available_unseen=5, slider_pct=50.0)
    assert angles_hi == 1
    assert MIN_PHOTO_DELAY_S <= dwell_hi <= 10.0

    angles_amb, dwell_amb = choose_photo_plan(
        score=6.0, available_unseen=4, is_ambient=True, slider_pct=1.0
    )
    assert angles_amb == 1
    assert MIN_PHOTO_DELAY_S <= dwell_amb <= MAX_PHOTO_DELAY_S

    angles_fast, dwell_fast = choose_photo_plan(score=9.5, available_unseen=3, slider_pct=100.0)
    assert angles_fast == 1
    assert MIN_PHOTO_DELAY_S <= dwell_fast <= MAX_PHOTO_DELAY_S


def test_quota_prefilter_and_fallback_garbage_rejection() -> None:
    # Pure conversational filler / 1-word ambiguous Whisper clips skip Gemini quota
    assert has_curatable_speech("Haven't they?") is False
    assert has_curatable_speech("Got ya.") is False
    assert has_curatable_speech("There we go.") is False
    assert has_curatable_speech("Yes. You want to make it correct.") is False
    assert has_curatable_speech("launch") is False
    assert has_curatable_speech("It's not working very well") is False

    # Substantive visual topics & trivia questions pass immediately
    assert has_curatable_speech("That's a cool hot air balloon") is True
    assert has_curatable_speech("Who won the 1998 Super Bowl?") is True
    assert has_curatable_speech("We need shoe glue for the sole") is True
    assert has_curatable_speech("giraffe") is True

    # Dismiss / complaint cues
    assert is_dismiss_photo_cue("That's the wrong photo") is True
    assert is_dismiss_photo_cue("Still the same picture") is True
    assert is_meta_app_complaint("It's not working very well") is True

    # Regex-fallback non-nouns & awkward topics from 2026-11-28 spin are blocked
    for bad in ("crowded", "correct", "phrase", "catching", "blowing", "saturday", "morning", "bathroom"):
        assert is_rejected_curate_topic(bad, bad, score=7.0, is_answer=False) is True

    assert is_rejected_curate_topic("colorful hot air balloon", "balloon", score=9.0) is False
    assert is_rejected_curate_topic("canberra", "canberra", score=10.0, is_answer=True) is False


def test_atmosphere_cast_framing_and_personal_album_validation() -> None:
    pkt = encode_cast_message(
        "sender-0", "receiver-0", "urn:x-cast:test", '{"ok":true}'
    )
    assert decode_cast_message_body(pkt[4:]) == (
        "sender-0",
        "receiver-0",
        "urn:x-cast:test",
        '{"ok":true}',
    )
    assert is_allowed_personal_album_url("https://photos.app.goo.gl/AbCdEf123") is True
    assert is_allowed_personal_album_url("http://127.0.0.1/bad") is False

    html = (
        'AF_initDataCallback({data:[["1",'
        '["https://lh3.googleusercontent.com/pw/AP1GczSampleLandscape01",1920,1080]]]})'
    )
    assert parse_google_photos_album_html(html) == [
        "https://lh3.googleusercontent.com/pw/AP1GczSampleLandscape01=w1920-h1080"
    ]
