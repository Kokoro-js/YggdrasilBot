"""What vision models get for still and animated images, and what goes to QQ."""

import io
import os

import pytest
from PIL import Image

from yggdrasil.domain.media import compact_image, model_image


def _gif(frames: list[Image.Image], durations: list[int]) -> bytes:
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return out.getvalue()


def _solid(color: str, size: tuple[int, int] = (120, 120)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_still_image_is_passed_through_without_a_note() -> None:
    out = io.BytesIO()
    _solid("red").save(out, "PNG")
    image = model_image(out.getvalue())
    assert (image.data, image.times, image.note) == (out.getvalue(), (), "")


def test_animation_becomes_one_sheet_with_a_frame_per_change() -> None:
    # A long hold, a 0.1 s flash, another hold: three frames, timed by playback, not by frame count.
    blob = _gif([_solid("red"), _solid("blue"), _solid("green")], [1000, 100, 1000])
    image = model_image(blob)
    assert image.times == pytest.approx((0.0, 1.0, 1.1))
    assert image.duration == pytest.approx(2.1)
    assert "3 帧" in image.note
    assert "2.1 秒" in image.note
    with Image.open(io.BytesIO(image.data)) as sheet:
        assert not getattr(sheet, "is_animated", False)
        assert sheet.width > 120  # several frames side by side


def test_a_small_local_change_counts_as_a_new_frame() -> None:
    blink = _solid("white", (240, 240))
    blink.paste(_solid("black", (30, 30)), (100, 60))
    image = model_image(_gif([_solid("white", (240, 240)), blink], [500, 500]))
    assert image.times == pytest.approx((0.0, 0.5))


def test_animation_that_never_changes_is_treated_as_a_still() -> None:
    blob = _gif([_solid("red"), _solid("red"), _solid("red")], [100, 100, 100])
    image = model_image(blob)
    assert (image.times, image.note) == ((), "")


def test_long_animation_keeps_at_most_sixteen_frames_from_start_to_end() -> None:
    # One frame over the cap, each big enough that the sheet has to be scaled down to fit.
    frames = [_solid(("red", "green", "blue")[i % 3], (400, 300)) for i in range(17)]
    image = model_image(_gif(frames, [100] * 17))
    assert len(image.times) == 16
    assert (image.times[0], image.times[-1]) == pytest.approx((0.0, 1.6))
    with Image.open(io.BytesIO(image.data)) as sheet:
        assert max(sheet.size) <= 1568


def test_zero_delay_frames_play_at_a_tenth_of_a_second() -> None:
    blob = _gif([_solid(c) for c in ("red", "blue", "green", "yellow")], [0, 0, 0, 0])
    image = model_image(blob)
    assert image.times == pytest.approx((0.0, 0.1, 0.2, 0.3))
    assert image.duration == pytest.approx(0.4)


def _encoded(image: Image.Image, fmt: str) -> bytes:
    out = io.BytesIO()
    image.save(out, fmt)
    return out.getvalue()


def test_someone_elses_small_picture_goes_to_qq_untouched() -> None:
    for fmt in ("PNG", "JPEG"):
        blob = _encoded(_solid("red"), fmt)
        assert compact_image(blob) == blob


def test_a_format_qq_does_not_show_is_converted_whatever_its_size() -> None:
    with Image.open(io.BytesIO(compact_image(_encoded(_solid("red"), "BMP")))) as sent:
        assert (sent.format, sent.size, sent.convert("RGB").getpixel((0, 0))) == ("WEBP", (120, 120), (255, 0, 0))


def test_a_picture_over_the_send_limit_shrinks_in_bytes_and_keeps_its_size_and_transparency() -> None:
    noisy = Image.frombytes("RGBA", (512, 512), os.urandom(512 * 512 * 4))
    blob = _encoded(noisy, "PNG")
    assert len(blob) > 600 * 1024
    sent = compact_image(blob)
    assert len(sent) <= 600 * 1024
    with Image.open(io.BytesIO(sent)) as img:
        assert (img.format, img.size, img.mode) == ("WEBP", (512, 512), "RGBA")
        assert img.getchannel("A").getextrema() != (255, 255)


def test_an_animation_goes_to_qq_as_it_is() -> None:
    # QQ shows an animated WebP as a still, so an animation is never re-encoded, not even one the bot made.
    blob = _gif([_solid("red"), _solid("blue")], [100, 100])
    assert compact_image(blob, ours=True) == blob
