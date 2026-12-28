"""Video to GIF: X serves its GIFs as mp4, which QQ shows as a video."""

import io

import av
import av.filter
from av.error import BlockingIOError as NotYet
from av.error import EOFError as Drained
from av.video.frame import VideoFrame

_FPS = 15
_MAX_SECONDS = 20
_WIDTHS = (480, 360, 240)  # tried in turn until the GIF fits
MAX_BYTES = 8 * 1024 * 1024


def from_video(data: bytes, max_bytes: int = MAX_BYTES) -> bytes:
    """The first ``_MAX_SECONDS`` of a video as a looping GIF, narrower when it would be over ``max_bytes`` (the
    narrowest is returned as it is). Raises ``av.FFmpegError`` / ``ValueError`` when it can't be read. Takes seconds:
    call it in a thread."""
    gif = b""
    for width in _WIDTHS:
        gif = _encode(data, width)
        if len(gif) <= max_bytes:
            break
    return gif


def _encode(data: bytes, width: int) -> bytes:
    out = io.BytesIO()
    with (
        av.open(io.BytesIO(data), "r") as source,
        av.open(out, "w", format="gif", options={"loop": "0"}) as target,
    ):
        if not source.streams.video:
            raise ValueError("no video in the file")
        video = source.streams.video[0]
        graph = av.filter.Graph()
        entry = graph.add_buffer(template=video)
        fps = graph.add("fps", str(_FPS))
        scale = graph.add("scale", f"w=min({width}\\,iw):h=-2:flags=lanczos")
        split = graph.add("split")
        palette = graph.add("palettegen", "stats_mode=diff")
        use = graph.add("paletteuse", "dither=bayer:bayer_scale=4:diff_mode=rectangle")
        end = graph.add("buffersink")
        entry.link_to(fps)
        fps.link_to(scale)
        scale.link_to(split)
        split.link_to(use, 0, 0)
        split.link_to(palette, 1, 0)
        palette.link_to(use, 0, 1)
        use.link_to(end)
        graph.configure()
        for frame in source.decode(video):
            if frame.time is not None and frame.time >= _MAX_SECONDS:
                break
            graph.push(frame)
        graph.push(None)
        stream = None
        while True:
            # The palette needs every frame, so nothing comes out before the end of the video went in.
            try:
                frame = graph.pull()
            except (Drained, NotYet):
                break
            assert isinstance(frame, VideoFrame)
            if stream is None:
                stream = target.add_stream("gif", rate=_FPS)
                codec = stream.codec_context
                codec.width, codec.height, codec.pix_fmt = frame.width, frame.height, "pal8"
            target.mux(stream.encode(frame))
        if stream is None:
            raise ValueError("no frames in the video")
        target.mux(stream.encode(None))
    return out.getvalue()
