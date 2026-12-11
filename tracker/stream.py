"""Live frames in, a live picture out. Copied from Dubli's software/dubli-core/detect.py (frames, newest, LiveOut),
which also loads TensorRT at import; the tracker needs none of that."""
import glob, os, sys

import cv2


def frames(src):
    """Photo files, a video file, a camera number or a stream URL (tcp://...) -> (name, frame, fps or None). Same loop for all."""
    if len(src) == 1 and (src[0].isdigit() or not src[0].lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))):
        if '://' in src[0]:  # stream: FFmpeg reader (GStreamer has no tcp://), wait up to 10 min for the sender
            cap = cv2.VideoCapture(src[0], cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 600000])
        else:
            cap = cv2.VideoCapture(int(src[0]) if src[0].isdigit() else src[0])
        if not cap.isOpened():
            sys.exit(f'cannot open {src[0]}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        name = 'live' if src[0].isdigit() or '://' in src[0] else os.path.basename(src[0])
        for frame in (newest(cap) if name == 'live' else until_end(cap)):
            yield name, frame, fps
        cap.release()
        return
    for path in sorted(p for s in src for p in glob.glob(os.path.expanduser(s))):
        frame = cv2.imread(path)
        if frame is not None:
            yield os.path.basename(path), frame, None


def until_end(cap):
    """Every frame of a file, in order. (iter(read, None) compares each frame with None: an error on arrays.)"""
    while (frame := cap.read()[1]) is not None:
        yield frame


def newest(cap):
    """Live source: always hand out the newest frame and drop the ones we were too slow for, so the delay can't grow."""
    import threading
    latest, done, cond = [None], [False], threading.Condition()

    def reader():
        while True:
            ok, f = cap.read()
            with cond:
                latest[0], done[0] = (f, False) if ok else (latest[0], True)
                cond.notify()
            if not ok:
                return
    threading.Thread(target=reader, daemon=True).start()
    while True:
        with cond:
            cond.wait_for(lambda: latest[0] is not None or done[0])
            f, latest[0] = latest[0], None
        if f is None:
            return
        yield f


PAGE = b"""<!doctype html><meta name=viewport content="width=device-width"><title>ArmTwin tracker</title>
<body style="margin:0;background:#000"><img id=v alt="" style="width:100vw;height:100vh;object-fit:contain">
<script>
let n = 0; const v = document.getElementById('v');
async function next() {  // ask for the newest frame only after the last one arrived: the delay can't pile up
  try {
    const r = await fetch('/frame.jpg?after=' + n, {cache: 'no-store'});
    n = +r.headers.get('X-Frame');
    const url = URL.createObjectURL(await r.blob());
    v.onload = () => URL.revokeObjectURL(url);
    v.src = url;
  } catch (e) { await new Promise(ok => setTimeout(ok, 1000)); }
  next();
}
next();
</script>"""


class LiveOut:
    """BGR frames -> a live picture at http://127.0.0.1:PORT/. The page fetches the newest frame, shows it, then asks
    again, so a slow browser or network gets fewer frames instead of a growing delay (pushing every frame as MJPEG
    queued ~80 frames in the tunnel, 7 Dec 2026). Bound to localhost only, so nobody else on the network sees the
    camera: reach it from the Mac with ssh -L PORT:localhost:PORT."""
    def __init__(self, port):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.jpg, self.n, self.cond = None, 0, threading.Condition()
        out = self

        class Viewer(BaseHTTPRequestHandler):
            def do_GET(self):
                if not self.path.startswith('/frame.jpg'):
                    return self.reply(PAGE, 'text/html; charset=utf-8')
                after = int(self.path.partition('after=')[2] or 0)
                with out.cond:  # wait for a frame newer than the one the page has (at most 5 s)
                    out.cond.wait_for(lambda: out.n > after, timeout=5)
                    jpg, n = out.jpg, out.n
                if jpg is None:
                    return self.send_error(503, 'no picture yet')
                self.reply(jpg, 'image/jpeg', n)

            def reply(self, body, kind, n=0):
                self.send_response(200)
                for k, v in (('Content-Type', kind), ('Content-Length', len(body)), ('Cache-Control', 'no-store'), ('X-Frame', n)):
                    self.send_header(k, str(v))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass
        self.srv = ThreadingHTTPServer(('127.0.0.1', port), Viewer)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def write(self, frame):
        jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        with self.cond:
            self.jpg, self.n = jpg, self.n + 1
            self.cond.notify_all()

    def close(self):
        self.srv.shutdown()
