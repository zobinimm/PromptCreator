#!/usr/bin/env python3
"""下载 NHK やさしいことばニュース 的「ニュースを聞く」音频。

用法:
    getNhkEasy.py "https://news.web.nhk/news/easy/20261211de90313/20261211de90313.html" -o "test.mp3"

流程: 启动内嵌的 Edge(headless) -> CDP 监听网络请求 -> 点击「ニュースを聞く」-> 捕获 m3u8 流地址 -> ffmpeg 转存为 mp3。
"""

import argparse
import base64
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0"
)


class MiniWebSocket:
    """仅用于本地 CDP 的最小 WebSocket 客户端，不依赖第三方包。"""

    def __init__(self, ws_url, open_timeout=15):
        parsed = urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path + (("?" + parsed.query) if parsed.query else "")
        key = base64.b64encode(os.urandom(16)).decode("ascii")

        raw = socket.create_connection((host, port), timeout=open_timeout)
        if parsed.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
        raw.settimeout(open_timeout)

        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"Origin: http://{host}:{port}\r\n"
            "\r\n"
        )
        raw.sendall(request.encode("ascii"))

        data = b""
        while b"\r\n\r\n" not in data:
            chunk = raw.recv(4096)
            if not chunk:
                raw.close()
                raise RuntimeError("WebSocket 握手失败：连接已关闭")
            data += chunk
        header, _, remaining = data.partition(b"\r\n\r\n")
        if b" 101 " not in header.split(b"\r\n", 1)[0]:
            raw.close()
            raise RuntimeError("WebSocket 握手失败：" + header.decode("utf-8", "replace")[:200])

        self.sock = raw
        self.buffer = remaining

    def send(self, text):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        length = len(payload)
        head = bytearray([0x81])
        if length < 126:
            head.append(0x80 | length)
        elif length < 65536:
            head.append(0x80 | 126)
            head.extend(struct.pack("!H", length))
        else:
            head.append(0x80 | 127)
            head.extend(struct.pack("!Q", length))
        head.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(head) + masked)

    def recv(self, timeout):
        deadline = time.time() + timeout
        while True:
            frame = self._read_frame(deadline)
            if frame is not None:
                return frame.decode("utf-8", "replace")

    def _read_frame(self, deadline):
        while True:
            if len(self.buffer) >= 2:
                first, second = self.buffer[0], self.buffer[1]
                opcode = first & 0x0F
                length = second & 0x7F
                masked = bool(second & 0x80)
                index = 2
                if length == 126:
                    if len(self.buffer) < index + 2:
                        self._fill(index + 2 - len(self.buffer), deadline)
                        continue
                    length = struct.unpack("!H", self.buffer[index:index + 2])[0]
                    index += 2
                elif length == 127:
                    if len(self.buffer) < index + 8:
                        self._fill(index + 8 - len(self.buffer), deadline)
                        continue
                    length = struct.unpack("!Q", self.buffer[index:index + 8])[0]
                    index += 8
                if masked:
                    if len(self.buffer) < index + 4:
                        self._fill(index + 4 - len(self.buffer), deadline)
                        continue
                    mask = self.buffer[index:index + 4]
                    index += 4
                if len(self.buffer) < index + length:
                    self._fill(index + length - len(self.buffer), deadline)
                    continue
                payload = self.buffer[index:index + length]
                self.buffer = self.buffer[index + length:]
                if masked:
                    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
                if opcode == 0x9:
                    self._send_control(payload, 0xA)
                    continue
                if opcode in (0x1, 0x2):
                    return payload
                continue
            self._fill(2 - len(self.buffer), deadline)

    def _send_control(self, payload, opcode):
        head = bytearray([0x80 | opcode, 0x80 | len(payload)])
        mask = os.urandom(4)
        head.extend(mask)
        head.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
        self.sock.sendall(bytes(head))

    def _fill(self, size, deadline):
        left = deadline - time.time()
        if left <= 0:
            raise TimeoutError("WebSocket 接收超时")
        self.sock.settimeout(left)
        chunk = self.sock.recv(size)
        if not chunk:
            raise RuntimeError("WebSocket 连接已关闭")
        self.buffer += chunk

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class CDPClient:
    """极简 CDP 客户端：发送命令并把事件缓存起来供后续扫描。"""

    def __init__(self, ws_url):
        self.ws = MiniWebSocket(ws_url, open_timeout=15)
        self.msg_id = 0
        self.events = []

    def send(self, method, params=None, timeout=30):
        self.msg_id += 1
        current_id = self.msg_id
        self.ws.send(json.dumps({"id": current_id, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"CDP 命令 {method} 超时")
            msg = json.loads(self.ws.recv(timeout=left))
            if msg.get("id") == current_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP 命令 {method} 失败: {msg['error']}")
                return msg.get("result", {})
            if "method" in msg:
                self.events.append(msg)

    def evaluate(self, expression, timeout=20, await_promise=False):
        try:
            result = self.send(
                "Runtime.evaluate",
                {"expression": expression, "returnByValue": True, "awaitPromise": await_promise},
                timeout,
            )
        except TimeoutError:
            return None
        if "exceptionDetails" in result:
            return None
        return result.get("result", {}).get("value")

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def find_edge():
    candidates = [
        os.environ.get("EDGE_PATH"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("msedge"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(Path(path))
    raise FileNotFoundError("找不到 Edge，请通过环境变量 EDGE_PATH 指定 msedge.exe 的路径")


def find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path
    for rel in ("dev/ffmpeg-*/bin/ffmpeg.exe", "ffmpeg/bin/ffmpeg.exe"):
        matches = sorted(Path("C:/").glob(rel))
        if matches:
            return str(matches[0])
    raise FileNotFoundError("找不到 ffmpeg，请安装后加入 PATH，或用 --ffmpeg 指定路径")


def wait_endpoint(port, timeout=25):
    url = f"http://127.0.0.1:{port}/json/version"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                return json.load(resp)
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Edge 调试端口未就绪")


def pick_page_target(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as resp:
        targets = json.load(resp)
    for target in targets:
        if target.get("type") == "page" and target.get("url", "").startswith("about:blank"):
            return target["webSocketDebuggerUrl"]
    for target in targets:
        if target.get("type") == "page":
            return target["webSocketDebuggerUrl"]
    raise RuntimeError("Edge 中没有可用的页面目标")


def is_audio_hls(url):
    return (
        "media.vd.st.nhk" in url
        and ".m3u8" in url
        and ("/news/easy_audio/" in url or "/news/easy/" in url)
    )


def stream_url_from_events(events):
    candidates = []
    for event in events:
        if event.get("method") != "Network.requestWillBeSent":
            continue
        url = event.get("params", {}).get("request", {}).get("url", "")
        if is_audio_hls(url):
            candidates.append(url)
    if not candidates:
        return None

    def score(url):
        return (
            2 if "aka_me_session_id" in url else 0,
            1 if "aka_media_format_type" in url else 0,
            len(url),
        )

    return max(candidates, key=score)


SOURCE_JS = r"""
(function () {
  function collect(root) {
    var found = [];
    try {
      var sources = root.querySelectorAll('source');
      for (var i = 0; i < sources.length; i++) {
        var u = sources[i].src || sources[i].getAttribute('src') || '';
        if (u.indexOf('.m3u8') > -1) found.push(u);
      }
      var videos = root.querySelectorAll('video');
      for (var j = 0; j < videos.length; j++) {
        if (videos[j].currentSrc) found.push(videos[j].currentSrc);
      }
      var frames = root.querySelectorAll('iframe');
      for (var k = 0; k < frames.length; k++) {
        try { found = found.concat(collect(frames[k].contentDocument)); } catch (e) {}
      }
    } catch (e) {}
    return found;
  }
  var urls = collect(document).filter(function (u) {
    return u.indexOf('media.vd.st.nhk') > -1 && u.indexOf('.m3u8') > -1;
  });
  return urls.length ? urls[0] : '';
})()
"""

VIDEO_DONE_JS = r"""
(function () {
  function scan(root) {
    var videos = root.querySelectorAll('video');
    for (var i = 0; i < videos.length; i++) {
      if (videos[i].ended) return true;
    }
    var frames = root.querySelectorAll('iframe');
    for (var j = 0; j < frames.length; j++) {
      try { if (scan(frames[j].contentDocument)) return true; } catch (e) {}
    }
    return false;
  }
  return scan(document) ? '1' : '';
})()
"""

SEEK_JS = r"""
(function () {
  var count = 0;
  function scan(root) {
    var videos = root.querySelectorAll('video');
    for (var i = 0; i < videos.length; i++) {
      try {
        var v = videos[i];
        if (v.duration && isFinite(v.duration)) {
          v.currentTime = Math.max(0, v.duration - 1);
          count++;
        }
      } catch (e) {}
    }
    var frames = root.querySelectorAll('iframe');
    for (var j = 0; j < frames.length; j++) {
      try { scan(frames[j].contentDocument); } catch (e) {}
    }
  }
  scan(document);
  return count;
})()
"""

BUTTON_JS = r"""
(function () {
  var b = document.querySelector('a.js-open-audio, .js-open-audio');
  return b ? b.outerHTML : '';
})()
"""

# NHK ONE 首次访问会弹出利用确认，按普通用户的方式勾选并继续（默认选择个人/家庭用途）。
CONSENT_JS = r"""
(function () {
  var out = {checkbox: false, start: false, cont: false};
  var label = Array.from(document.querySelectorAll('label')).find(function (e) {
    return e.textContent.indexOf('内容について確認しました') > -1;
  });
  if (label) {
    var cb = label.querySelector('input[type=checkbox]');
    if (cb && !cb.checked) { cb.click(); out.checkbox = true; }
  }
  var radio = document.querySelector('input[type=radio][value=household]');
  if (radio && !radio.checked) radio.click();
  var start = Array.from(document.querySelectorAll('button')).find(function (e) {
    return e.textContent.trim() === 'サービスの利用を開始する';
  });
  if (start && !window.__nhkStartClicked) {
    window.__nhkStartClicked = true;
    start.click();
    out.start = true;
  }
  var cont = Array.from(document.querySelectorAll('button, a')).find(function (e) {
    var t = e.textContent;
    return t.indexOf('確認して進む') > -1 || t.indexOf('Continue') > -1;
  });
  if (cont && !window.__nhkContClicked) {
    window.__nhkContClicked = true;
    cont.click();
    out.cont = true;
  }
  return JSON.stringify(out);
})()
"""


def wait_for_button(cdp, timeout):
    deadline = time.time() + timeout
    start_clicked = False
    cont_clicked = False
    while time.time() < deadline:
        html = cdp.evaluate(BUTTON_JS, 8)
        if html:
            return True
        state = json.loads(cdp.evaluate(CONSENT_JS, 8) or "{}")
        if state.get("checkbox"):
            print("检测到 NHK ONE 利用确认，正在勾选确认框…")
        if state.get("start") and not start_clicked:
            start_clicked = True
            print("正在点击「サービスの利用を開始する」…")
        if state.get("cont") and not cont_clicked:
            cont_clicked = True
            print("正在点击「確認して進む / Continue」…")
        cdp.events.clear()
        time.sleep(0.5)
    return False


def click_button(cdp):
    clicked = cdp.evaluate(
        "(function(){var b=document.querySelector('a.js-open-audio, .js-open-audio');"
        "if(!b) return false; b.click(); return true;})()"
    )
    return bool(clicked)


def wait_for_stream(cdp, timeout):
    """用 Fetch 域在 Edge 请求媒体响应的瞬间截获数据，避免重放签名 URL。"""
    cdp.send(
        "Fetch.enable",
        {
            "patterns": [
                {"urlPattern": "*media.vd.st.nhk*", "requestStage": "Response"}
            ]
        },
        timeout=10,
    )
    deadline = time.time() + timeout
    last_click_retry = time.time()
    last_asset_time = time.time()
    stream_url = None
    assets = {}
    try:
        while time.time() < deadline:
            events = list(cdp.events)
            cdp.events.clear()
            for event in events:
                if event.get("method") != "Fetch.requestPaused":
                    continue
                params = event.get("params", {})
                request_id = params.get("requestId")
                url = params.get("request", {}).get("url", "")
                if "/news/easy_audio/" not in url:
                    try:
                        cdp.send("Fetch.continueResponse", {"requestId": request_id}, timeout=10)
                    except Exception:
                        pass
                    continue
                if ".m3u8" in url and not stream_url:
                    stream_url = url
                try:
                    body = cdp.send(
                        "Fetch.getResponseBody", {"requestId": request_id}, timeout=20
                    )
                    data = body.get("body", "")
                    if body.get("base64Encoded"):
                        data = base64.b64decode(data)
                    assets[url] = data
                    last_asset_time = time.time()
                except Exception:
                    pass
                try:
                    cdp.send("Fetch.continueResponse", {"requestId": request_id}, timeout=10)
                except Exception:
                    cdp.send("Fetch.continueRequest", {"requestId": request_id}, timeout=10)
            segments = [
                url for url in assets
                if ".m3u8" not in url and (".aac" in url or ".ts" in url)
            ]
            if len(segments) >= 14:
                break
            if segments and time.time() - last_asset_time > 15:
                break
            if stream_url and time.time() - last_click_retry > 3.0:
                last_click_retry = time.time()
                cdp.evaluate(
                    "(function(){var f=Array.from(document.querySelectorAll('iframe')).find(function(x){"
                    "return x.src && x.src.indexOf('audio-v6')>-1;});"
                    "var d=f?f.contentDocument:document;"
                    "var m=d.querySelector('video,audio');"
                    "if(m){m.muted=false;var p=m.play();if(p&&p.catch)p.catch(function(){});"
                    "if(m.duration)m.currentTime=Math.min(m.duration-3,30);}return !!m;})()",
                    5,
                )
            elif time.time() - last_click_retry > 6.0:
                last_click_retry = time.time()
                cdp.evaluate(
                    "(function(){var b=document.querySelector('a.js-open-audio, .js-open-audio');"
                    "if(b && !b.classList.contains('is-active')) b.click(); return true;})()"
                )
            time.sleep(0.3)
    finally:
        try:
            cdp.send("Fetch.disable", timeout=10)
        except Exception:
            pass
    return stream_url, assets


def export_cookies(cdp, path):
    result = cdp.send("Network.getAllCookies", timeout=10)
    lines = ["# Netscape HTTP Cookie File"]
    for cookie in result.get("cookies", []):
        domain = cookie.get("domain", "")
        if "nhk" not in domain:
            continue
        flag = "TRUE" if domain.startswith(".") else "FALSE"
        secure = "TRUE" if cookie.get("secure") else "FALSE"
        expires = int(cookie.get("expires", 0) or 0)
        lines.append(
            "\t".join(
                [
                    domain,
                    flag,
                    cookie.get("path", "/"),
                    secure,
                    str(expires),
                    cookie.get("name", ""),
                    cookie.get("value", ""),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fetch_bytes(url, cookie_file, referer, timeout=60):
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if not curl:
        raise RuntimeError("找不到 curl.exe")
    cmd = [
        curl,
        "--location",
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        str(timeout),
        "--user-agent",
        USER_AGENT,
        "--referer",
        referer,
        "--cookie",
        str(cookie_file),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
    if proc.returncode != 0:
        raise RuntimeError(f"下载失败: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout


def pick_variant_url(master_url, text):
    variants = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line or line.startswith("#") or ".m3u8" not in line:
            continue
        bandwidth = 0
        if index > 0 and lines[index - 1].startswith("#EXT-X-STREAM-INF"):
            match = re.search(r"BANDWIDTH=(\d+)", lines[index - 1])
            if match:
                bandwidth = int(match.group(1))
        variants.append((bandwidth, urljoin(master_url, line)))
    if variants:
        variants.sort(key=lambda item: item[0])
        return variants[0][1]
    return master_url


def pick_variant_url(master_url, text):
    lines = text.splitlines()
    variants = []
    for index, line in enumerate(lines):
        if not line or line.startswith("#") or ".m3u8" not in line:
            continue
        bandwidth = 0
        if index > 0 and lines[index - 1].startswith("#EXT-X-STREAM-INF"):
            match = re.search(r"BANDWIDTH=(\d+)", lines[index - 1])
            if match:
                bandwidth = int(match.group(1))
        variants.append((bandwidth, urljoin(master_url, line)))
    if variants:
        variants.sort(key=lambda item: item[0])
        return variants[0][1]
    return master_url


def find_n_m3u8dl(script_dir):
    candidates = [
        script_dir / "tools" / "N_m3u8DL-RE.exe",
        script_dir / "N_m3u8DL-RE.exe",
        shutil.which("N_m3u8DL-RE"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return str(Path(path))
    raise FileNotFoundError(
        "找不到 N_m3u8DL-RE.exe，请放到脚本目录的 tools 文件夹，或加入 PATH"
    )


def convert_to_mp3(ffmpeg, assets, output, timeout=900):
    workdir = Path(tempfile.mkdtemp(prefix="getNhkEasy_hls_"))
    try:
        key_data = None
        for url, data in assets.items():
            if "serve.key" in url:
                key_data = data if isinstance(data, bytes) else data.encode()
                break
        if key_data is not None:
            (workdir / "key.key").write_bytes(key_data)

        segments = []
        for url, data in assets.items():
            if ".m3u8" in url or not (".aac" in url or ".ts" in url):
                continue
            match = re.search(r"(\d+)\.(?:aac|ts)", url)
            order = int(match.group(1)) if match else len(segments)
            segments.append((order, data))
        if not segments:
            raise RuntimeError("未能从 Edge 截获音频分片")
        segments.sort(key=lambda item: item[0])

        names = []
        for index, (_, data) in enumerate(segments):
            name = f"seg{index:05d}.aac"
            (workdir / name).write_bytes(data if isinstance(data, bytes) else data.encode())
            names.append(name)

        lines = ["#EXTM3U", "#EXT-X-VERSION:3", "#EXT-X-TARGETDURATION:10", "#EXT-X-MEDIA-SEQUENCE:1"]
        if key_data is not None:
            lines.append('#EXT-X-KEY:METHOD=AES-128,URI="key.key"')
        for name in names:
            lines.extend(["#EXTINF:10.0,", name])
        lines.append("#EXT-X-ENDLIST")
        local_playlist = workdir / "local.m3u8"
        local_playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-allowed_extensions",
            "ALL",
            "-i",
            str(local_playlist),
            "-vn",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(output),
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg 转换失败:\n{proc.stderr.strip()}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def kill_tree(proc):
    if proc.poll() is not None:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:
        proc.terminate()


def main():
    parser = argparse.ArgumentParser(description="下载 NHK Easy 新闻音频并保存为 mp3")
    parser.add_argument("url", help="NHK やさしいことばニュース 文章页 URL")
    parser.add_argument("-o", "--output", default=None, help="输出 mp3 文件名（相对路径基于脚本所在目录）")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg 可执行文件路径")
    parser.add_argument("--timeout", type=int, default=180, help="等待按钮/音频流的秒数")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    output = Path(args.output) if args.output else Path(Path(urlparse_path(args.url)).stem + ".mp3")
    if not output.is_absolute():
        output = script_dir / output
    output.parent.mkdir(parents=True, exist_ok=True)

    edge = find_edge()
    ffmpeg = args.ffmpeg or find_ffmpeg()
    port = free_port()
    profile = tempfile.mkdtemp(prefix="getNhkEasy_")

    edge_proc = None
    cdp = None
    try:
        edge_proc = subprocess.Popen(
            [
                edge,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--autoplay-policy=no-user-gesture-required",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--remote-allow-origins=*",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
                "--window-size=1280,900",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_endpoint(port)
        cdp = CDPClient(pick_page_target(port))
        cdp.send("Page.enable")
        cdp.send("Network.enable")
        cdp.send("Runtime.enable")
        frame_id = cdp.send("Page.getFrameTree", timeout=10)["frameTree"]["frame"]["id"]

        print(f"打开页面: {args.url}")
        cdp.send("Page.navigate", {"url": args.url})

        if not wait_for_button(cdp, args.timeout):
            raise RuntimeError("未找到「ニュースを聞く」按钮，页面可能未加载完成或结构已变化")
        print("找到「ニュースを聞く」按钮，正在点击…")
        if not click_button(cdp):
            raise RuntimeError("点击「ニュースを聞く」按钮失败")

        stream_url, assets = wait_for_stream(cdp, args.timeout)
        if not stream_url:
            raise RuntimeError("未能捕获音频流地址（m3u8）")
        print(f"捕获音频流: {stream_url}")
        print(f"已截获 {len(assets)} 项媒体响应，正在转换为 mp3…")

        convert_to_mp3(ffmpeg, assets, output)
        print(f"已保存: {output}")
        return 0
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        if os.environ.get("GETNHKEASY_DEBUG"):
            traceback.print_exc()
        return 1
    finally:
        if cdp:
            cdp.close()
        if edge_proc:
            kill_tree(edge_proc)
        shutil.rmtree(profile, ignore_errors=True)


def urlparse_path(url):
    from urllib.parse import urlparse

    return urlparse(url).path


if __name__ == "__main__":
    sys.exit(main())
