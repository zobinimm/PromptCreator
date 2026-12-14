# -*- coding: utf-8 -*-
"""
Download an NHK News Web Easy article's audio as M4A on Windows.

The page only requests the signed HLS stream after the "ニュースを聞く" button
is clicked, so this script opens the article in a real browser, clicks that
button, captures the resulting signed ``.m3u8`` request together with its
headers, and hands the URL to FFmpeg.

Some articles also embed a *video*, whose HLS stream is requested before any
click. Both are ``.m3u8``, so the script tells them apart by CDN path: the
article audio is served from ``/news/easy_audio/`` while an embedded video is
served from ``/news/nd/``. Only the audio is downloaded.

The captured stream is HE-AAC packed as ADTS. By default it is decoded and
re-encoded to **MP3 at 256 kbps** (``libmp3lame``), which plays on virtually
any device. Pass ``--copy`` to skip re-encoding and keep the original AAC track
in an M4A container instead; that mode names FFmpeg's ``aac_adtstoasc`` filter
explicitly because its *automatic* path fails on this stream ("Input packet too
small") and truncates the file.

NHK occasionally publishes a damaged AAC frame. Its decoder then emits a short
(~20-50 ms) burst of noise reaching dozens of times full scale, heard as a loud
crackle. FFmpeg cannot drop such frames, so by default the decoded audio is
scanned for those impossible-amplitude bursts and only those spans are faded
down to the surrounding level (pass ``--no-repair`` to keep everything as-is).

Requirements:
    py -m pip install playwright numpy
    py -m playwright install chromium
    Install FFmpeg (with libmp3lame) and make sure ffmpeg.exe is in PATH.

Usage:
    py nhk_easy_audio.py
    py nhk_easy_audio.py "https://news.web.nhk/news/easy/ARTICLE_ID/ARTICLE_ID.html"
    py nhk_easy_audio.py "ARTICLE_URL" -o "my_news.mp3"
    py nhk_easy_audio.py "ARTICLE_URL" --bitrate 320k   # different MP3 bitrate
    py nhk_easy_audio.py "ARTICLE_URL" --no-repair      # do not touch the audio
    py nhk_easy_audio.py "ARTICLE_URL" --copy           # keep original AAC (M4A)
"""

from __future__ import annotations

import argparse
import asyncio
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# Windows consoles often use a legacy code page (cp932, cp936, ...) that cannot
# encode every character in this script's Japanese/Chinese output. Keep the
# console's own encoding but stop it from raising UnicodeEncodeError on output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass


DEFAULT_URL = (
    "https://news.web.nhk/news/easy/20261204de86351/"
    "20261204de86351.html"
)

BROWSER_HEADERS = {
    "user-agent",
    "referer",
    "origin",
    "cookie",
    "authorization",
}

# The page plays audio through an iframe opened by this "listen" button.
AUDIO_BUTTON_SELECTORS = [
    "a.js-open-audio",
    "a.article-buttons__audio",
    "button.js-open-audio",
    "[aria-label*='聞く']",
    "a:has-text('ニュースを聞く')",
]

# Direct .m3u8 index names NHK uses for the audio HLS manifest.
MASTER_MANIFEST_NAMES = ("index.m3u8", "index_64k.m3u8")

# The article audio is served from the dedicated "/easy_audio/" CDN path, while
# an article's *embedded video* is served from "/news/nd/". Both are HLS
# (``.m3u8``), so the path is what tells them apart.
AUDIO_CDN_PATH = "/easy_audio/"
VIDEO_CDN_PATH = "/news/nd/"

# Output defaults: MP3 encoded by LAME at 256 kbps, which any device can play.
DEFAULT_BITRATE = "256k"
MP3_ENCODERS = ("libmp3lame", "mp3_mf")
MP3_EXTENSION = ".mp3"
COPY_EXTENSION = ".m4a"


def safe_filename(value: str, extension: str = MP3_EXTENSION) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    return (value[:120] or "NHK_Easy_audio") + extension


def resolve_output(requested: str | None, title: str, *, copy: bool) -> Path:
    """Pick the output path, forcing the extension that matches the container.

    An MP3 encode must end in ``.mp3`` and a stream copy must end in ``.m4a`` so
    the file never lies about its contents; a caller-supplied suffix is corrected.
    """
    extension = COPY_EXTENSION if copy else MP3_EXTENSION
    if not requested:
        return Path(safe_filename(title, extension))
    path = Path(requested)
    if path.suffix.lower() != extension:
        path = path.with_suffix(extension)
    return path


def is_audio_request(url: str, audio_ids: set[str]) -> bool:
    """True if the request is the article's audio, never an embedded video.

    NHK serves the article audio as HLS (``.m3u8``) from ``/news/easy_audio/``,
    but an article's embedded video is also HLS, from ``/news/nd/``. Matching on
    the path (plus the audio ``voiceId`` once it is known) keeps the two apart
    instead of grabbing whichever ``.m3u8`` shows up first.
    """
    path = urlsplit(url).path.lower()
    if not path.endswith((".m3u8", ".m4a")):
        return False
    if VIDEO_CDN_PATH in path:
        return False
    if AUDIO_CDN_PATH in path:
        return True
    if audio_ids and any(aid in url for aid in audio_ids):
        return True
    # Unknown path: only trust an explicit audio file, never a bare playlist.
    return path.endswith(".m4a")


def make_ffmpeg_headers(request_headers: dict[str, str]) -> str:
    lines = []
    for key, value in request_headers.items():
        if not value or key.startswith(":"):
            continue
        name = key.lower()
        if name in BROWSER_HEADERS:
            display_name = {
                "user-agent": "User-Agent",
                "referer": "Referer",
                "origin": "Origin",
                "cookie": "Cookie",
                "authorization": "Authorization",
            }[name]
            lines.append(f"{display_name}: {value}")
    return "".join(line + "\r\n" for line in lines)


def make_ffmpeg_command(
    ffmpeg: str,
    url: str,
    headers: str,
    output: Path,
    *,
    copy: bool = False,
    bitrate: str = DEFAULT_BITRATE,
    encoder: str | None = None,
    pcm: bool = False,
) -> list[str]:
    """Build the FFmpeg command that downloads and converts the audio.

    With ``pcm=True`` the captured stream is decoded to raw float32 PCM (used to
    inspect and repair the audio before a single MP3 encode).

    By default the captured HE-AAC stream is decoded and re-encoded to MP3 with
    LAME at ``bitrate`` (256 kbps), which plays on virtually any device.

    With ``copy=True`` the original AAC track is copied into an M4A container
    instead: no quality loss and much faster. NHK packs that AAC as ADTS inside
    an HLS (``.m3u8``) playlist, and FFmpeg's *automatic* ``aac_adtstoasc``
    filter fails on it ("Input packet too small") while returning a non-zero
    exit code after a truncated write, so that mode names the filter explicitly.
    """
    is_hls = urlsplit(url).path.lower().endswith(".m3u8")
    command = [ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "warning"]
    if headers:
        command += ["-headers", headers]
    command += [
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",
        "-i", url,
        "-map", "0:a:0",
        "-vn",
    ]
    if pcm:
        command += [
            "-ac", str(REPAIR_CHANNELS),
            "-ar", str(REPAIR_SAMPLE_RATE),
            "-f", "f32le",
        ]
    elif copy:
        if is_hls:
            command += ["-c:a", "copy", "-bsf:a", "aac_adtstoasc"]
        else:  # already an MP4/M4A stream: copy without the ADTS filter
            command += ["-c:a", "copy"]
        command += ["-movflags", "+faststart"]
    else:
        command += [
            "-c:a", encoder or MP3_ENCODERS[0],
            "-b:a", bitrate,
            "-id3v2_version", "3",
        ]
    command.append(str(output))
    return command


def media_duration(ffmpeg: str, target: Path) -> float | None:
    """Return the audio duration in seconds via ffprobe, or None if unknown."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        candidate = Path(ffmpeg).with_name("ffprobe.exe")
        ffprobe = str(candidate) if candidate.exists() else None
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(target)],
            capture_output=True, text=True, timeout=30,
        )
        return float(proc.stdout.strip())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Corrupt-frame noise repair
#
# NHK's published audio occasionally contains a damaged AAC frame. The decoder
# then emits a short (~20-50 ms) burst of noise whose samples can reach dozens
# of times full scale, which is heard as a loud crackle. FFmpeg decodes the rest
# of the stream fine but has no option to discard these frames, so the decoded
# PCM is scanned for those impossible-amplitude bursts and only those spans are
# faded back down to the surrounding level.
# ---------------------------------------------------------------------------

REPAIR_SAMPLE_RATE = 48000
REPAIR_CHANNELS = 2
REPAIR_BLOCK_MS = 5.0        # analysis resolution
REPAIR_PERCENTILE = 98.0     # "loud programme level" reference
REPAIR_ABS_FLOOR = 1.5       # never touch anything below this amplitude
REPAIR_RATIO = 8.0           # burst = this many times the loud level
REPAIR_GAP_MS = 40.0         # merge bursts closer than this
REPAIR_GUARD_MS = 12.0       # extend each burst by this much
REPAIR_FADE_MS = 6.0         # fade in/out so the fix is click-free


def _load_numpy():
    try:
        import numpy  # noqa: WPS433 (imported lazily; optional dependency)
        return numpy
    except Exception:
        return None


def find_corrupt_bursts(mono, sample_rate: int = REPAIR_SAMPLE_RATE):
    """Return [(start_sample, end_sample), ...] spans that look like decoder noise.

    A damaged AAC frame decodes into a burst whose amplitude dwarfs the rest of
the programme, so a span is flagged when its short-term peak rises far above
the loud-programme reference (and above any plausible natural transient).
    """
    np = _load_numpy()
    if np is None or mono.size == 0:
        return []
    block = max(1, int(sample_rate * REPAIR_BLOCK_MS / 1000.0))
    nb = mono.size // block
    if nb == 0:
        return []
    peaks = mono[: nb * block].reshape(nb, block).max(axis=1)
    reference = float(np.percentile(peaks, REPAIR_PERCENTILE))
    threshold = max(REPAIR_ABS_FLOOR, REPAIR_RATIO * reference)
    flagged = np.flatnonzero(peaks > threshold)
    if flagged.size == 0:
        return []
    gap = max(1, int(REPAIR_GAP_MS / REPAIR_BLOCK_MS))
    runs = []
    start = prev = int(flagged[0])
    for value in flagged[1:]:
        value = int(value)
        if value - prev > gap:
            runs.append((start, prev))
            start = value
        prev = value
    runs.append((start, prev))
    return [(s * block, min(mono.size, (e + 1) * block)) for s, e in runs]


def repair_corrupt_audio(audio, sample_rate: int = REPAIR_SAMPLE_RATE):
    """Fade corrupt bursts down to the local background; (audio, span_count)."""
    np = _load_numpy()
    if np is None:
        return audio, 0
    stereo = audio.ndim == 2
    mono = np.abs(audio).max(axis=1) if stereo else np.abs(audio)
    spans = find_corrupt_bursts(mono, sample_rate)
    if not spans:
        return audio, 0
    guard = int(sample_rate * REPAIR_GUARD_MS / 1000.0)
    fade = max(1, int(sample_rate * REPAIR_FADE_MS / 1000.0))
    context = int(sample_rate * 0.15)
    out = audio.copy()
    for start, end in spans:
        lo = max(0, start - guard)
        hi = min(mono.size, end + guard)
        segment = out[lo:hi]
        peak = float(np.max(np.abs(segment))) or 1.0
        around = np.concatenate([
            mono[max(0, lo - context):lo],
            mono[hi:min(mono.size, hi + context)],
        ]) if mono.size else np.array([0.0])
        level = float(np.median(around)) if around.size else 0.05
        gain = min(1.0, max(level, 0.01) / peak)
        length = hi - lo
        envelope = np.full(length, gain)
        f = min(fade, length // 2)
        if f > 1:
            ramp = np.linspace(gain, 1.0, f)
            envelope[:f] = ramp
            envelope[-f:] = ramp[::-1]
        if stereo:
            segment *= envelope[:, None]
        else:
            segment *= envelope
    return out, len(spans)


def download_master(
    ffmpeg: str,
    url: str,
    headers: str,
    output: Path,
    *,
    copy: bool,
    bitrate: str,
    encoders,
    repair: bool,
) -> subprocess.CompletedProcess:
    """Download the captured stream and write ``output`` in a single pass.

    MP3 mode decodes the HLS audio to PCM, optionally heals corrupt-frame noise,
    and encodes to MP3 once (never an MP3 re-encode, so there is no generation
    loss). Copy mode simply remuxes the original AAC stream.
    """
    if copy:
        if output.exists():
            output.unlink()
        return subprocess.run(
            make_ffmpeg_command(ffmpeg, url, headers, output, copy=True),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    temp_dir = None
    try:
        usable_encoders = list(encoders) or [MP3_ENCODERS[0]]
        if repair and _load_numpy() is not None:
            temp_dir = tempfile.mkdtemp(prefix="nhk_fix_")
            pcm = Path(temp_dir) / "audio.raw"
            decode = subprocess.run(
                make_ffmpeg_command(
                    ffmpeg, url, headers, pcm, copy=True, pcm=True,
                ),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if (decode.returncode == 0 and pcm.exists()
                    and pcm.stat().st_size > 0):
                np = _load_numpy()
                audio = np.fromfile(pcm, dtype="<f4")
                usable = audio.size - (audio.size % REPAIR_CHANNELS)
                audio = audio[:usable].reshape(-1, REPAIR_CHANNELS)
                repaired, spans = repair_corrupt_audio(audio, REPAIR_SAMPLE_RATE)
                if spans:
                    repaired.astype("<f4").tofile(pcm)
                    print(f"[INFO] 检测到 {spans} 处损坏帧杂音，已将其音量降至背景水平。")
                return _encode_pcm(
                    ffmpeg, pcm, output, bitrate=bitrate,
                    encoders=usable_encoders,
                )
            print("[WARN] 无法解码音频以检测杂音，改为直接编码。")
        elif repair:
            print("[WARN] 未安装 NumPy，跳过杂音检测（pip install numpy）。")

        result = None
        for encoder in usable_encoders:
            if output.exists():
                output.unlink()
            result = subprocess.run(
                make_ffmpeg_command(
                    ffmpeg, url, headers, output,
                    copy=False, bitrate=bitrate, encoder=encoder,
                ),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if (result.returncode == 0 and output.exists()
                    and output.stat().st_size > 0):
                return result
        return result
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _encode_pcm(ffmpeg, pcm: Path, output: Path, *, bitrate: str, encoders):
    """Encode a raw float32 PCM file to MP3 (single encode, no generation loss)."""
    result = None
    for encoder in encoders:
        if output.exists():
            output.unlink()
        result = subprocess.run(
            [ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "warning",
             "-f", "f32le", "-ar", str(REPAIR_SAMPLE_RATE),
             "-ac", str(REPAIR_CHANNELS), "-i", str(pcm),
             "-c:a", encoder or MP3_ENCODERS[0], "-b:a", bitrate,
             "-id3v2_version", "3", str(output)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if (result.returncode == 0 and output.exists()
                and output.stat().st_size > 0):
            return result
        tail = "\n".join((result.stderr or "").splitlines()[-6:])
        if tail:
            print("[FFMPEG] " + tail.replace("\n", "\n[FFMPEG] "))
    return result


def click_audio_button(page) -> bool:
    """Click the 'ニュースを聞く' button that starts the audio HLS stream."""
    for selector in AUDIO_BUTTON_SELECTORS:
        try:
            element = page.query_selector(selector)
            if element and element.is_visible():
                element.click(timeout=3000)
                return True
        except Exception:
            continue
    return False


# Clicking "ニュースを聞く" injects NHK's audio player iframe.
AUDIO_PLAYER_IFRAME = "iframe[src*='player/audio-v6.html']"


def audio_player_open(page) -> bool:
    """True once clicking the button has injected NHK's audio player iframe."""
    try:
        return bool(
            page.query_selector(AUDIO_PLAYER_IFRAME)
            or page.query_selector("iframe[src*='easy_audio']")
        )
    except Exception:
        return False


def audio_voice_id(page) -> str | None:
    """Return the article audio's ``voiceId`` from the player iframe, if open.

    The player iframe is
    ``/news/easy/player/audio-v6.html?voiceId=<id>.m4a&title=...``. ``voiceId``
    uniquely identifies the article's audio, which lets the script accept the
    audio manifest while still rejecting an embedded video's stream.
    """
    try:
        element = page.query_selector(AUDIO_PLAYER_IFRAME)
        if element is None:
            return None
        src = element.get_attribute("src") or ""
    except Exception:
        return None
    match = re.search(r"[?&]voiceId=([^&]+)", src)
    if not match:
        return None
    voice_id = match.group(1)
    if voice_id.lower().endswith(".m4a"):
        voice_id = voice_id[:-4]
    return voice_id or None


# NHK's first-visit consent dialog. Its confirm button is disabled until the
# user actively agrees, so it must be accepted by the user, not by the script.
CONSENT_MARKERS = ("サービスの利用を開始する", "利用を開始する", "利用規約に同意")


def consent_gate_present(page) -> bool:
    """True if NHK's terms/consent dialog is currently showing."""
    for marker in CONSENT_MARKERS:
        try:
            element = page.query_selector(f"text={marker}")
            if element and element.is_visible():
                return True
        except Exception:
            continue
    return False


def load_article_page(page, url: str) -> None:
    """Open the article and give its scripts time to attach the audio handler.

    The "ニュースを聞く" button only works once the page bundle has fully
    initialized, so wait for ``networkidle`` (falling back to a DOM load plus a
    short settle) before the script tries to click it.
    """
    try:
        page.goto(url, wait_until="networkidle", timeout=60000)
    except PlaywrightTimeoutError:
        # The page keeps polling, so networkidle may never be reached; the page
        # is normally fully loaded by now anyway.
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(2000)


def start_audio(page, captured: list, audio_ids: set[str], timeout_s: int) -> bool:
    """Click the "ニュースを聞く" button until the audio request is observed.

    The audio HLS stream is only requested after the button is clicked, so this
    retries the click until a ``.m3u8``/``.m4a`` audio request has been
    captured, or until the timeout elapses. Because the button *toggles* the
    player, it is only clicked while the player is closed, otherwise a second
    click would close the player again. On a fresh browser profile NHK shows a
    consent dialog whose confirm button stays disabled until the user agrees to
    the terms, so the script only warns about it. Returns True once the audio
    request was captured.
    """
    deadline = time.time() + timeout_s
    warned_consent = False
    while time.time() < deadline and not captured:
        # Only click while the player is closed: the button toggles, so clicking
        # again after the player opened would close it.
        if audio_player_open(page):
            voice_id = audio_voice_id(page)
            if voice_id:
                audio_ids.add(voice_id)
        else:
            if click_audio_button(page):
                print("[INFO] 已点击“ニュースを聞く”按钮，正在获取音频……")
                # Give the player time to open before clicking again.
                page.wait_for_timeout(2500)
                voice_id = audio_voice_id(page)
                if voice_id:
                    audio_ids.add(voice_id)
                continue

        if not warned_consent and consent_gate_present(page):
            print("\n[ACTION] 检测到 NHK 使用条款/确认对话框。")
            print("         请在浏览器中勾选并点击“サービスの利用を開始する”以继续。")
            warned_consent = True

        page.wait_for_timeout(500)

    return bool(captured)


def capture_audio_request(page, captured: list[dict], audio_ids: set[str]) -> None:
    seen: set[str] = set()

    def on_request(request):
        # ``all_headers()`` is asynchronous under the hood. If the browser
        # starts tearing down while a request is still in flight, the awaited
        # task is cancelled and a ``CancelledError`` is raised. That class
        # derives from ``BaseException`` (Python 3.8+), so it is NOT caught by
        # ``except Exception`` -- it must be listed explicitly. Otherwise the
        # error escapes into asyncio's event loop, which prints the confusing
        # "Exception in callback ... resume" traceback at shutdown.
        teardown_errors = (Exception, asyncio.CancelledError)
        try:
            url = request.url
            if url in seen:
                return
            # Only the article's audio, never an embedded video's stream.
            if not is_audio_request(url, audio_ids):
                return
            try:
                headers = request.all_headers()
            except teardown_errors:
                # Fall back to the synchronously cached headers; if even those
                # are unavailable, skip this race instead of crashing.
                try:
                    headers = dict(request.headers)
                except teardown_errors:
                    return
            seen.add(url)
            captured.append({
                "url": url,
                "headers": headers,
                "resource_type": request.resource_type,
            })
        except teardown_errors:
            # Ignore any other teardown race instead of surfacing a traceback.
            return
        print("\n[OK] 捕获到音频请求：")
        print(url)

    page.on("request", on_request)


def launch_browser(playwright, profile_dir: Path):
    """Prefer installed Microsoft Edge; fall back to Playwright Chromium."""
    profile_dir.mkdir(parents=True, exist_ok=True)

    try:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            channel="msedge",
            headless=False,
            accept_downloads=False,
        )
        print("[INFO] 使用 Microsoft Edge。")
        return context, None
    except Exception as edge_error:
        print("[WARN] 无法启动 Edge，改用 Playwright Chromium。")
        print(f"       {edge_error}")
        browser = playwright.chromium.launch(headless=False)
        context = browser.new_context()
        return context, browser


def main() -> int:
    parser = argparse.ArgumentParser(
        description="通过浏览器捕获 NHK Easy 新闻音频并保存为 MP3（默认 256 kbps）"
    )
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help="NHK Easy 新闻 URL")
    parser.add_argument("-o", "--output", help="输出文件名（默认 .mp3；--copy 时为 .m4a）")
    parser.add_argument(
        "--wait",
        type=int,
        default=180,
        help="等待点击播放并捕获音频请求的秒数（默认 180）",
    )
    parser.add_argument(
        "--bitrate",
        default=DEFAULT_BITRATE,
        help=f"MP3 码率（默认 {DEFAULT_BITRATE}，例如 320k）",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="不解码，直接复制原始 AAC 音轨并保存为 M4A（最快、无损）",
    )
    parser.add_argument(
        "--no-repair",
        action="store_true",
        help="不做杂音检测/修复（默认会修复损坏帧造成的杂音）",
    )
    parser.add_argument(
        "--profile-dir",
        default=str(Path.home() / "AppData" / "Local" / "NHK_Easy_Audio_Profile"),
        help="浏览器用户数据目录（默认 %%LOCALAPPDATA%%\\NHK_Easy_Audio_Profile）",
    )
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[ERROR] 找不到 ffmpeg.exe。请先安装 FFmpeg 并将其加入 PATH。")
        print("        检查命令：ffmpeg -version")
        return 2

    if not args.url.startswith(("https://", "http://")):
        print("[ERROR] 请提供完整的 NHK 新闻 URL。")
        return 2

    captured: list[dict] = []
    audio_ids: set[str] = set()
    browser_context = None
    browser = None

    try:
        with sync_playwright() as playwright:
            browser_context, browser = launch_browser(playwright, Path(args.profile_dir))
            page = (
                browser_context.pages[0]
                if browser_context.pages
                else browser_context.new_page()
            )
            capture_audio_request(page, captured, audio_ids)

            print("[INFO] 正在打开 NHK Easy 新闻页面……")
            load_article_page(page, args.url)

            try:
                title = page.title()
            except Exception:
                title = "NHK_Easy_audio"

            # The audio stream is only requested after the "listen" button is
            # clicked. Click it automatically (a first-visit consent dialog, if
            # any, is left for the user to accept).
            if not captured:
                if start_audio(page, captured, audio_ids, args.wait):
                    print("[INFO] 已获取音频链接。")
                else:
                    print("\n请在打开的浏览器页面中：")
                    print("  1. 如出现使用确认页面，请按页面提示继续。")
                    print("  2. 点击新闻的“ニュースを聞く（听新闻）”播放按钮。")

            # Learn the audio voiceId from the player iframe (if it is open) so
            # any late manifest request can still be recognised as audio.
            if not captured:
                voice_id = audio_voice_id(page)
                if voice_id:
                    audio_ids.add(voice_id)

            print(f"脚本将在 {args.wait} 秒内等待真实的 .m3u8 / .m4a 请求。")

            deadline = time.time() + args.wait
            while not captured and time.time() < deadline:
                page.wait_for_timeout(500)

            if not captured:
                print("\n[ERROR] 没有捕获到 .m3u8 或 .m4a 请求。")
                print("请确认音频已开始播放；如果仍失败，请检查 F12 > Network。")
                return 3

            # Prefer the article-audio master manifest; it references the
            # variant playlist that FFmpeg follows automatically. Fall back to
            # any other captured audio request.
            def is_audio_path(url: str) -> bool:
                return AUDIO_CDN_PATH in urlsplit(url).path.lower()

            def is_master(url: str) -> bool:
                return urlsplit(url).path.lower().endswith(MASTER_MANIFEST_NAMES)

            def first_master(require_token: bool):
                for item in captured:
                    url = item["url"]
                    if (is_master(url) and is_audio_path(url)
                            and (not require_token or "hdnts" in url)):
                        return item
                return None

            chosen = (
                first_master(require_token=True)
                or first_master(require_token=False)
                or next((item for item in captured
                         if urlsplit(item["url"]).path.lower().endswith(".m3u8")),
                        None)
                or captured[0]
            )

            output = resolve_output(args.output, title, copy=args.copy)
            output.parent.mkdir(parents=True, exist_ok=True)
            headers = make_ffmpeg_headers(chosen["headers"])

            if args.copy:
                mode = "无损复制原始 AAC 音轨（M4A）"
                encoders: list[str | None] = [None]
            else:
                mode = f"MP3 编码（{args.bitrate}）"
                encoders = list(MP3_ENCODERS)

            repair = not args.copy and not args.no_repair
            print(f"[INFO] 下载方式：{mode}")
            print(f"[INFO] 输出文件：{output.resolve()}")
            if repair:
                print("[INFO] 正在解码以检测损坏帧杂音……")

            print("\n[INFO] 开始使用 FFmpeg 下载……")
            result = download_master(
                ffmpeg, chosen["url"], headers, output,
                copy=args.copy, bitrate=args.bitrate,
                encoders=encoders, repair=repair,
            )

            if result is None or result.returncode != 0:
                if result is not None:
                    tail = "\n".join((result.stderr or "").splitlines()[-12:])
                    if tail:
                        print("[FFMPEG] " + tail.replace("\n", "\n[FFMPEG] "))
                print("\n[ERROR] FFmpeg 下载失败。")
                print("可能原因：签名已过期、请求头不完整、或 NHK 更改了媒体接口。")
                print("请重新运行脚本，并在页面加载后立即点击播放。")
                return result.returncode if result is not None else 1

            if not output.exists() or output.stat().st_size == 0:
                print("[ERROR] FFmpeg 未生成有效文件。")
                return 4

            duration = media_duration(ffmpeg, output)

            print("\n[DONE] 下载完成。")
            print(f"文件：{output.resolve()}")
            print(f"大小：{output.stat().st_size:,} bytes")
            if duration:
                print(f"时长：{duration:.1f} 秒")
            return 0

    except PlaywrightTimeoutError as exc:
        print(f"[ERROR] 浏览器页面加载超时：{exc}")
        return 5
    except KeyboardInterrupt:
        print("\n[INFO] 用户取消。")
        return 130
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 1
    finally:
        if browser_context is not None:
            try:
                browser_context.close()
            except Exception:
                pass
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
