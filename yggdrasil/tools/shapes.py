"""Reading values of an unknown JSON answer, and writing times, counts, sizes and durations for a chat."""

from datetime import UTC, datetime, timedelta, timezone

CN_TZ = timezone(timedelta(hours=8))
MAX_COUNT = 10**15
"""Larger numbers are no count of anything, and overflow what is computed from them."""


def as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def as_list(value: object) -> list:
    return value if isinstance(value, list) else []


def as_text(value: object) -> str:
    return value if isinstance(value, str) else ""


def as_count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < MAX_COUNT else None


def epoch(value: object, *, ms: bool = False) -> datetime | None:
    """An epoch timestamp (a number, or digits in a string) in China time; ``None`` when it is not one."""
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) < 16:
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value / 1000 if ms else value, CN_TZ)
    except (OverflowError, OSError, ValueError):  # past the end of the calendar
        return None


def cn_time(moment: datetime) -> str:
    """``moment`` in China time, labelled: models otherwise mix it up with the UTC times of other pages."""
    return f"{cn_minute(moment)}（北京时间）"


def cn_minute(moment: datetime) -> str:
    """``moment`` in China time without the label, for a card."""
    return f"{moment.astimezone(CN_TZ):%Y-%m-%d %H:%M}"


def cn_datetime(stamp: object) -> str:
    """An API timestamp (ISO 8601; UTC when it names no zone) in China time, ``未知时间`` when it is not one."""
    try:
        moment = datetime.fromisoformat(str(stamp)) if stamp else None
        return cn_time(moment if moment.tzinfo else moment.replace(tzinfo=UTC)) if moment else "未知时间"
    except (ValueError, OverflowError):  # not a date, or one at the edge of the calendar
        return "未知时间"


def fmt_duration(seconds: int) -> str:
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def cn_count(value: int) -> str:
    if value >= 100_000_000:
        return f"{value / 100_000_000:.1f}亿"
    if value >= 10_000:
        return f"{value / 10_000:.1f}万"
    return str(value)


def fmt_size(size: int) -> str:
    for unit, scale in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if size >= scale:
            return f"{size / scale:.1f} {unit}"
    return f"{size} B"
