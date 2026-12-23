"""Lucky-imaging stacker for Moon and planet videos.

  python stacker.py video [video ...] [--join] [--type moon|planet] [--sharpen 1.0]
                    [--bayer RGGB|GRBG|GBRG|BGGR|MONO] [--keep 35] [--out FOLDER]

Original videos are only ever read. Results go to a "Stacked" folder beside the first video.
"""

import argparse, ctypes, mmap, os, random, re, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Pool, shared_memory, cpu_count
import cv2, numpy as np

WORKERS = max(2, min(16, cpu_count() - 2))
T0 = time.time()


def say(*a):
    """Print a message with the time since the start."""
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def G(x, s, sy=0):
    """Gaussian blur."""
    return cv2.GaussianBlur(x, (0, 0), s, sigmaY=sy)


# ------------------------------------------------------------------ reading
PATTERNS = {8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR"}


class Video:
    """SER, uncompressed AVI, or anything OpenCV can decode (MP4, MOV...)."""

    def __init__(s, path, bayer=None):
        s.path = path
        s.start = s.end = None
        s.kind = "raw"
        s.half = s.flip = False
        s.be = False
        pat = s.sidecar()
        with open(path, "rb") as f:
            head = f.read(178)
        if head[:14] == b"LUCAM-RECORDER":
            _, col, _, s.w, s.h, bit, n = struct.unpack("<7i", head[14:42])
            s.ch = 3 if col >= 100 else 1
            s.dt = np.uint16 if bit > 8 else np.uint8
            s.rgb = col != 101
            s.size = s.w * s.h * s.ch * s.dt().itemsize
            s.stride = s.w * s.ch
            s.off = [178 + s.size * i for i in range(min(n, (os.path.getsize(path) - 178) // s.size))]
            pat = PATTERNS.get(col, pat if col else (pat or "MONO"))
        elif not (head[:4] == b"RIFF" and s.avi()):
            s.kind = "cv"
            c = cv2.VideoCapture(path)
            ok, f = c.read()
            if not ok:
                raise ValueError("cannot read this video")
            s.h, s.w = f.shape[:2]
            s.full = s.w, s.h
            s.ch = 3
            s.rgb = False
            s.dt = np.uint8
            s.n = max(1, int(c.get(cv2.CAP_PROP_FRAME_COUNT)))
            c.release()
        if s.kind == "raw":
            s.n = len(s.off)
        if s.n < 20:
            raise ValueError(f"only {s.n} frames, too few to stack")
        s.bayer = "RGB" if s.ch == 3 else (bayer or pat or "RGGB")
        s.guess = s.ch == 1 and not (bayer or pat)

    def shrink(s, on=True):  # half size, for 4K phone videos whose pixels are finer than their detail
        if on != s.half:
            s.w, s.h = (s.w // 2, s.h // 2) if on else (s.full[0], s.full[1])
            s.half = on

    def sidecar(s):  # capture settings text file written by SharpCap-style apps and the SeeStar
        """Read the capture program's text file: Bayer pattern, start and end time."""
        for p in (s.path + ".txt", os.path.splitext(s.path)[0] + ".txt"):
            if os.path.exists(p):
                t = open(p, errors="ignore").read()

                def when(k):
                    m = re.search(k + r"\s*=\s*(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?)", t)
                    return datetime.fromisoformat(m[1]).timestamp() if m else None

                s.start, s.end = when("StartCapture"), when("EndCapture")
                m = re.search(r"(?:Debayer Type|Bayer)\s*=\s*(\w+)", t)
                if m:
                    return {"RG": "RGGB", "GR": "GRBG", "GB": "GBRG", "BG": "BGGR"}.get(m[1].upper()[:2])
        return None

    def avi(s):
        """Find the frames of an uncompressed AVI. Returns False if it is compressed."""
        with open(s.path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            i = m.find(b"strf", 0, 1 << 16)
            if i < 0:
                return False
            s.w, h = struct.unpack("<ii", m[i + 12 : i + 20])
            s.h = abs(h)
            (bit,) = struct.unpack("<H", m[i + 22 : i + 24])
            cc = m[i + 24 : i + 28]
            if bit not in (8, 24) or cc not in (b"\0\0\0\0", b"Y800", b"GREY", b"Y8  ", b"DIB "):
                return False
            s.ch = 3 if bit == 24 else 1
            s.dt = np.uint8
            s.rgb = False
            s.flip = h > 0 and cc not in (b"Y800", b"GREY", b"Y8  ")
            s.stride = (s.w * bit // 8 + 3) // 4 * 4
            s.size = s.stride * s.h
            s.off = []
            i = m.find(b"indx", 0, 1 << 16)
            if i > 0:
                for e in range(struct.unpack("<I", m[i + 12 : i + 16])[0]):
                    (q,) = struct.unpack("<Q", m[i + 32 + 16 * e : i + 40 + 16 * e])
                    if not q or m[q : q + 2] != b"ix":
                        break
                    (ne,) = struct.unpack("<I", m[q + 12 : q + 16])
                    (base,) = struct.unpack("<Q", m[q + 20 : q + 28])
                    s.off += [
                        base + int(o)
                        for o, z in np.frombuffer(m[q + 32 : q + 32 + 8 * ne], "<u4").reshape(-1, 2)
                        if z & 0x7FFFFFFF == s.size
                    ]
            if not s.off:  # no index: hop from frame to frame
                for tg in (b"00db", b"00dc"):
                    tag = tg + struct.pack("<I", s.size)
                    p = m.find(tag, 0, 1 << 24)
                    while p >= 0:
                        s.off.append(p + 8)
                        p = m.find(tag, p + 8 + s.size)
                    if s.off:
                        break
            s.off = [o for o in s.off if o + s.size <= len(m)]
            return bool(s.off)

    def shape(s, a):
        a = a.reshape(s.h, s.stride)[:, : s.w * s.ch]
        a = a[::-1] if s.flip else a
        if s.ch == 1:
            return a
        a = a.reshape(s.h, s.w, 3)
        return a if s.rgb else a[..., ::-1]

    def frames(s, ids):
        """Yield (position, frame) reading forwards only (kind to hard drives)."""
        if s.kind == "cv":
            c = cv2.VideoCapture(s.path)
            at = 0
            for j, i in enumerate(ids):
                while at < i and c.grab():
                    at += 1
                ok, f = c.read()
                at += 1
                if not ok:
                    break
                yield j, (cv2.resize(f, (s.w, s.h), interpolation=cv2.INTER_AREA) if s.half else f)[..., ::-1]
            c.release()
            return
        with open(s.path, "rb", buffering=0) as f:
            for j, i in enumerate(ids):
                f.seek(s.off[i])
                b = bytearray(s.size)
                v = memoryview(b)
                g = 0
                while g < s.size:
                    q = f.readinto(v[g:])
                    if not q:
                        return
                    g += q
                yield j, s.shape(np.frombuffer(b, s.dt))


K3 = np.float32([1, 2, 1]) / 4


def mono_of(f, bayer):
    """Brightness image of one frame, whatever its colour layout."""
    f = f.astype("f4")
    if f.ndim == 3:
        return f[..., 0] * 0.25 + f[..., 1] * 0.5 + f[..., 2] * 0.25
    return f if bayer == "MONO" else cv2.sepFilter2D(f, -1, K3, K3)  # cancels the colour mosaic


def plane_map(bayer, h, w):
    """Which colour (0 = R, 1 = G, 2 = B) each pixel of a Bayer frame recorded."""
    yy, xx = np.mgrid[:h, :w]
    p = np.array(["RGB".index(c) for c in bayer]).reshape(2, 2)
    return p[yy % 2, xx % 2].astype("i4")


def free_ram():
    """Bytes that can safely be used."""

    class M(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in "abcdefg"
        ]

    m = M()
    m.l = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return min(m.b, m.d)  # free RAM, or what Windows will still promise to programs if that is less


def survey(v):
    """Sample frames: brightness scale, where the target is, how big it is."""
    S = [f.copy() for _, f in v.frames(np.linspace(0, v.n - 1, 24).astype(int))]
    top = max(int(f.max()) for f in S)
    scale = 1.0 if v.dt == np.uint8 else 255.0 / (2 ** int(np.ceil(np.log2(max(top, 255) + 1))) - 1)
    box = []
    size = []
    for f in S:
        m = mono_of(f, v.bayer) * scale
        k = max(1, min(v.w, v.h) // 500)
        m = cv2.resize(m, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        m = G(m, 1.5)
        m -= np.percentile(m, 2)
        n, _, st, _ = cv2.connectedComponentsWithStats((m > 0.2 * np.percentile(m, 99.95)).astype("u1"))
        if n < 2:
            continue
        x, y, w, h, _ = st[1 + st[1:, 4].argmax()] * k
        box.append((x, y, x + w, y + h))
        size.append(max(w, h))
    if not box:
        raise ValueError("no bright target found")
    b = np.array(box)
    return scale, (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), float(np.median(size))


# ------------------------------------------------------------------ shared maths
def peak(c):
    """Position (finer than one pixel) and height of the best match in a correlation map."""
    y, x = np.unravel_index(c.argmax(), c.shape)
    s = c[y, x]
    if 0 < x < c.shape[1] - 1 and 0 < y < c.shape[0] - 1:
        f = lambda a, b, d: 0.5 * (a - d) / (a - 2 * b + d - 1e-12)
        return x + f(c[y, x - 1], s, c[y, x + 1]), y + f(c[y - 1, x], s, c[y + 1, x]), s
    return x, y, 0


def psf(s, b=4):
    """Blur shape of moving air (Moffat profile) of width s."""
    n = int(max(15, 5 * s))
    r = np.arange(-n, n + 1)
    p = (1 + (r[:, None] ** 2 + r**2) / (2 * b * s * s)) ** -b
    return (p / p.sum()).astype("f4")


def deconvolve(L, s, n, ped):  # Richardson-Lucy
    """Undo blur of width s with n rounds of Richardson-Lucy."""
    p = psf(s)
    d = np.maximum(L, 0).astype("f4") + ped
    x = d.copy()
    for _ in range(n):
        x *= cv2.filter2D(d / np.maximum(cv2.filter2D(x, -1, p, borderType=1), 1e-3), -1, p, borderType=1)
    return x - ped


def resolution(a, b):
    """Correlate two independent half-stacks: returns curve and finest frequency (cycles/pixel) that is still real."""
    n = min(700, *a.shape) // 2 * 2
    y, x = (a.shape[0] - n) // 2, (a.shape[1] - n) // 2
    w = np.hanning(n)[:, None] * np.hanning(n)
    f = np.fft.fftfreq(n)
    R = (np.hypot(f[:, None], f) * 40).astype(int)
    A, B = [np.fft.fft2((q[y : y + n, x : x + n] - q[y : y + n, x : x + n].mean()) * w) for q in (a, b)]
    g = lambda z: np.bincount(R.ravel(), z.ravel().real)[:20]
    c = g(A * B.conj()) / np.sqrt(g(abs(A) ** 2) * g(abs(B) ** 2) + 1e-9)
    i = next((k for k in range(1, 20) if c[k] < 0.5), 19)
    return c, max(0.05, (i - 1 + (c[i - 1] - 0.5) / max(c[i - 1] - c[i], 1e-3) + 0.5) / 40)


def ratio(t, h, w):  # accumulator -> image, patching rarely-hit pixels
    c, n = t[0].reshape(3, h, w), t[1].reshape(3, h, w)
    o = []
    for x, m in zip(c, n):
        lo = G(x, 1.5) / np.maximum(G(m, 1.5), 1e-6)
        o.append(np.where(m < 3, lo, x / np.maximum(m, 1e-6)))
    return np.array(o, "f4"), n


def align_colour(c, s0, s1, m):
    """Atmospheric dispersion: register red and blue onto green."""
    H, W = c[0].shape
    b = [G(x, s0) - G(x, s1) for x in c]
    y, x = H // 5, W // 5
    s = (slice(y, H - y), slice(x, W - x))
    o = []
    for i in range(3):
        p = peak(cv2.matchTemplate(b[i][s], b[1][s][m:-m, m:-m], cv2.TM_CCOEFF_NORMED))
        d = (p[0] - m, p[1] - m) if p[2] > 0.5 else (0, 0)
        o.append(
            cv2.warpAffine(c[i], np.float64([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), flags=2 | 16, borderMode=1)
        )
    return np.array(o)


def splat(ix, f, ok, M, chan):  # returns weighted sums for 3 colour planes
    if f.ndim == 3:
        i = ix[ok]
        return [
            np.concatenate([np.bincount(i, f[..., k][ok], M) for k in range(3)]),
            np.tile(np.bincount(i, None, M), 3),
        ], None
    i = (chan * M + ix)[ok]
    return [np.bincount(i, f[ok], 3 * M), np.bincount(i, None, 3 * M)], i


# ------------------------------------------------------------------ Moon / surface
SP, HALF, R = 32, 24, 7
FR = (0.35, 1.0)


class NoFrames:  # stands in for the frames if Windows never lets a helper reach them: the video is then skipped with a clear message
    def __getitem__(s, k):
        raise ValueError("Windows ran out of memory for this video - close other programs and try again")


def open_shared(nm, tries=40):
    for i in range(
        tries
    ):  # Windows can refuse for a moment when many helpers map a huge block at once (errors 8, 1450, 1455)
        try:
            return shared_memory.SharedMemory(name=nm)
        except OSError as e:
            if getattr(e, "winerror", 0) not in (8, 1450, 1455):
                raise
            time.sleep(random.uniform(0.2, 1.0))
    return None


def attach(a):
    """Connect a helper process to the shared video frames."""
    global F, _shm, H, Wd, BAY, SCALE, CHAN, FR
    cv2.setNumThreads(1)
    nm, sh, dt, BAY, SCALE, keep = a
    FR = (keep, 1.0)
    _shm = open_shared(nm)
    F = np.ndarray(sh, dt, buffer=_shm.buf) if _shm else NoFrames()
    H, Wd = sh[1:3]
    CHAN = plane_map(BAY, H, Wd) if BAY not in ("RGB", "MONO") else 1


def mono(k):
    return mono_of(F[k], BAY) * np.float32(SCALE)


def bp(m):
    """Keep only detail of the size used for alignment."""
    return G(m, 1) - G(m, 5)


def grade(k):
    """Sharpness score of frame k."""
    m = mono(k)
    return float((G(m, 1.0) - G(m, 3)).std() / max(m.mean(), 1e-3))


def small(m):
    """Quarter-size detail image for rough alignment."""
    return cv2.resize(G(m, 1.5) - G(m, 12), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)


def warp(m, A):
    """Move an image by the affine matrix A."""
    return cv2.warpAffine(
        m, A, (Wd, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT
    )


def shift_of(a):
    """Rough shift of a frame against the reference."""
    k, rs = a
    (dx, dy), s = cv2.phaseCorrelate(rs, small(mono(k)), cv2.createHanningWindow(rs.shape[::-1], cv2.CV_32F))
    return dx * 4, dy * 4, s


def fit(P, Q, w):
    """Affine matrix that best maps points P to Q, ignoring outliers."""
    X = np.c_[P, np.ones(len(P))]
    for _ in range(4):
        A = np.linalg.lstsq(X * w[:, None], Q * w[:, None], rcond=None)[0]
        e = np.hypot(*(X @ A - Q).T)
        w = w * (e < max(3 * np.median(e[w > 0]) if (w > 0).any() else 1, 0.5))
    return A.T


def register(a):
    """Align one frame to the reference: whole frame first, then every patch."""
    k, ref, P, sh, want = a
    m = mono(k)
    A = np.float64([[1, 0, sh[0]], [0, 1, sh[1]]])
    D = np.zeros((len(P), 3))
    for it in range(3):
        q = bp(warp(m, A))
        one = warp(np.ones_like(m), A)
        D[:] = 0
        D[:, :2] = R
        st = 1 if it else 1 + (len(P) > 200) * 2
        for j in range(0, len(P), st):
            x, y = P[j]
            if one[y - HALF - R, x - HALF - R] > 0.99 and one[y + HALF + R, x + HALF + R] > 0.99:
                D[j] = peak(
                    cv2.matchTemplate(
                        q[y - HALF - R : y + HALF + R + 1, x - HALF - R : x + HALF + R + 1],
                        ref[y - HALF : y + HALF + 1, x - HALF : x + HALF + 1],
                        cv2.TM_CCOEFF_NORMED,
                    )
                )
        d = D[:, :2] - R
        w = np.clip(D[:, 2] - 0.3, 0, 1)
        if (w > 0).sum() < 12:
            return None
        if it < 2:
            A = fit(P, np.c_[P + d, np.ones(len(P))] @ A.T, w)
    W_ = warp(m, A)
    n = G(W_, 0.9)
    h = n - G(n, 2)
    e = np.sqrt(G((h / (G(n, 8) + 5)) ** 2, 14))
    ql = np.where(D[:, 2] > 0, e[P[:, 1], P[:, 0]], 0)
    v = W_ > np.percentile(W_, 60)
    return (
        A,
        d.astype("f4"),
        D[:, 2].astype("f4"),
        ql.astype("f4"),
        float(W_[v].mean()),
        (W_ if want else None),
    )


def dense(P, v, w):
    """Spread values measured at the patch centres smoothly over the whole frame."""
    a = np.zeros((H // SP + 2, Wd // SP + 2), "f4")
    b = a.copy()
    i = P // SP
    a[i[:, 1], i[:, 0]] = v * w
    b[i[:, 1], i[:, 0]] = w
    a = G(a, 1.0) / (G(b, 1.0) + 0.02)
    s = 1 / SP
    return cv2.warpAffine(a, np.float32([[s, 0, -0.5], [0, s, -0.5]]), (Wd, H), flags=1 | 16, borderMode=1)


def drizzle(a):
    """Drop the pixels of some frames onto the output grid, weighted by local sharpness and also unweighted."""
    ks, P, res, Q, Z = a
    M = H * Wd * Z * Z
    yy, xx = np.mgrid[:H, :Wd].astype("f4")
    out = np.zeros((2, 2, 2, 3 * M), "f4")
    for k, (A, d, s, g), qk in zip(ks, res, Q):
        w = np.clip(s - 0.35, 0, 1) * (np.hypot(*d.T) < 5)
        dx, dy = dense(P, d[:, 0], w), dense(P, d[:, 1], w)
        qr = dense(P, qk, np.ones(len(P), "f4"))
        I = np.linalg.inv(np.vstack([A, [0, 0, 1]])).astype("f4")
        X = I[0, 0] * xx + I[0, 1] * yy + I[0, 2]
        Y = I[1, 0] * xx + I[1, 1] * yy + I[1, 2]
        dx, dy, qr = [cv2.remap(v, X, Y, 1, borderMode=1) for v in (dx, dy, qr)]
        u = np.rint((X - dx) * Z).astype("i4")
        t = np.rint((Y - dy) * Z).astype("i4")
        ok = (u >= 0) & (t >= 0) & (u < Wd * Z) & (t < H * Z)
        ix = t * Wd * Z + u
        f = F[k].astype("f4") * np.float32(SCALE * g)
        W_ = np.clip((qr - (1 - FR[0])) / 0.1 + 0.5, 0, 1)
        ch = range(3) if f.ndim == 3 else [None]
        if f.ndim == 3:
            i = ix[ok]
            w_ = W_[ok]
            nw_, n1_ = np.bincount(i, w_, M), np.bincount(i, None, M)
            for c in ch:
                v = f[..., c][ok]
                q = slice(c * M, c * M + M)
                out[0, k % 2, 0, q] += np.bincount(i, w_ * v, M)
                out[0, k % 2, 1, q] += nw_
                out[1, k % 2, 0, q] += np.bincount(i, v, M)
                out[1, k % 2, 1, q] += n1_
            continue
        for c in ch:
            i = ((CHAN if c is None else c) * M + ix)[ok]
            v = (f if c is None else f[..., c])[ok]
            w_ = W_[ok]
            out[0, k % 2, 0] += np.bincount(i, w_ * v, 3 * M)
            out[0, k % 2, 1] += np.bincount(i, w_, 3 * M)
            out[1, k % 2, 0] += np.bincount(i, v, 3 * M)
            out[1, k % 2, 1] += np.bincount(i, None, 3 * M)
    return out


def fine_detail(v, box, n=512):
    """4K compressed video: is there real detail finer than half size could hold? Returns how well two mini-stacks agree, coarse to fine."""
    x, y = [
        int(np.clip((a + b) // 2 - n // 2, 0, m - n))
        for a, b, m in ((box[0], box[2], v.w), (box[1], box[3], v.h))
    ]
    C = [mono_of(f[y : y + n, x : x + n], v.bayer).astype("f4") for _, f in v.frames(range(min(v.n, 240)))]
    b = lambda m: G(m, 1.5) - G(m, 12)
    C = [C[i] for i in np.argsort([-(G(m, 1) - G(m, 3)).std() for m in C])[:120]]
    w = cv2.createHanningWindow((n, n), cv2.CV_32F)
    r = C[0]
    for _ in range(2):
        S = [
            cv2.warpAffine(m, np.float64([[1, 0, d[0]], [0, 1, d[1]]]), (n, n), flags=2 | 16)
            for m in C
            for d in [cv2.phaseCorrelate(b(r), b(m), w)[0]]
        ]
        r = np.mean(S, 0).astype("f4")
    e = n // 10
    return resolution(*[np.mean(S[i::2], 0)[e:-e, e:-e] for i in (0, 1)])[0]


def stack_moon(v, scale, box, keep):
    """Grade, align and stack a Moon video. Returns the unsharpened picture and what is known about it."""
    pad = 70
    full = (box[2] - box[0] > 0.85 * v.w) or (box[3] - box[1] > 0.85 * v.h)
    x0, y0, x1, y1 = (
        (0, 0, v.w, v.h)
        if full
        else (max(0, box[0] - pad), max(0, box[1] - pad), min(v.w, box[2] + pad), min(v.h, box[3] + pad))
    )
    x0, y0 = int(x0) // 2 * 2, int(y0) // 2 * 2
    x1, y1 = x0 + (int(x1) - x0) // 2 * 2, y0 + (int(y1) - y0) // 2 * 2
    sh1 = (y1 - y0, x1 - x0) + ((3,) if v.ch == 3 else ())
    one = int(np.prod(sh1)) * v.dt().itemsize
    free = free_ram()
    cap = int(free * 0.4 / one)
    nw1 = int(np.clip(free * 0.25 / (sh1[0] * sh1[1] * 120), 2, WORKERS))
    n = min(v.n, max(cap, 50))
    ids = np.linspace(0, v.n - 1, n).astype(int)
    if n < v.n:
        say(f"  using {n} of {v.n} frames, spread evenly, to fit in memory")
    S = shared_memory.SharedMemory(create=True, size=n * one)
    try:
        fr = np.ndarray((n,) + sh1, v.dt, buffer=S.buf)
        init = ((S.name, (n,) + sh1, v.dt, v.bayer, scale, keep),)
        attach(init[0])
        with Pool(nw1, attach, init) as pool:
            jobs = []
            last = 0
            for j, f in v.frames(ids):
                fr[j] = f[y0:y1, x0:x1]
                if j % 100 == 99:
                    jobs.append(pool.map_async(grade, range(last, j + 1), chunksize=8))
                    last = j + 1
            n = j + 1
            jobs.append(pool.map_async(grade, range(last, n), chunksize=8))
            gr = np.array([q for g in jobs for q in g.get()])
            o = np.argsort(-gr)
            say(f"  read and graded {n} frames ({sh1[1]}x{sh1[0]})")
            use = np.sort(o[: min(3000, max(30, int(n * 0.6)))])
            top = o[: max(12, min(100, n // 8))]
            m0 = mono(o[0])
            g = pool.map(shift_of, [(k, small(m0)) for k in top])
            ref = np.zeros((H, Wd), "f4")
            c = ref.copy()
            for k, a in zip(top, g):
                A = np.float64([[1, 0, a[0]], [0, 1, a[1]]])
                ref += warp(mono(k), A)
                c += warp(np.ones_like(ref), A)
            ref /= np.maximum(c, 1)
            for rnd in range(2):
                b = bp(ref)
                e = np.sqrt(G(b * b, HALF / 2))
                lit = e[G(ref, 6) > 0.15 * np.percentile(ref, 99)]
                mg = HALF + R + 1
                P = np.array(
                    [
                        (x, y)
                        for y in range(SP // 2 + SP * (mg // SP), H - mg, SP)
                        for x in range(SP // 2 + SP * (mg // SP), Wd - mg, SP)
                        if x >= mg and y >= mg and e[y, x] > 0.35 * np.median(lit)
                    ]
                )
                if len(P) < 15:
                    raise ValueError("not enough surface detail to align on")
                if rnd:
                    break
                g = pool.map(shift_of, [(k, small(ref)) for k in top])
                q = [
                    z
                    for z in pool.map(register, [(k, b, P, a[:2], 1) for k, a in zip(top, g)], chunksize=2)
                    if z
                ]
                if len(q) < 5:
                    raise ValueError("frames do not match each other well enough to stack")
                ref = sum(z[5] for z in q) / np.maximum(sum((z[5] > 0).astype("f4") for z in q), 1)
            rs = small(ref)
            g = pool.map(shift_of, [(k, rs) for k in use], chunksize=8)
            res = pool.map(register, [(k, b, P, a[:2], 0) for k, a in zip(use, g)], chunksize=4)
            ok = [i for i, z in enumerate(res) if z and np.median(z[2][z[2] > 0]) > 0.4]
            if len(ok) < 20:
                raise ValueError("too few frames could be aligned")
            use = use[ok]
            res = [res[i] for i in ok]
            sc = np.array([z[2] for z in res])
            say(f"  aligned {len(ok)} frames on {len(P)} points, match {np.median(sc[sc > 0]):.2f}")
        Q = np.array([z[3] for z in res])
        Q = (Q.argsort(0).argsort(0) / len(Q)).astype("f4")
        br = np.array([z[4] for z in res])
        L = [(z[0], z[1], z[2], np.median(br) / z[4]) for z in res]

        def run(Z):
            nw = max(2, min(WORKERS - 4, int(free_ram() * 0.5 / (H * Wd * Z * Z * 24 * 4 * 2.2))))
            C = nw * 3
            tot = 0
            with Pool(nw, attach, init) as pool:
                for t in pool.imap_unordered(
                    drizzle, [(use[i::C], P, L[i::C], Q[i::C], Z) for i in range(C)]
                ):
                    tot = tot + t
            if v.bayer == "MONO":
                M = H * Wd * Z * Z
                tot = np.concatenate([tot[..., M : 2 * M]] * 3, -1)
            return tot

        def build(t, Z, hs=(0, 1)):
            hh, ww = H * Z, Wd * Z
            (c0, n0), (c1, n1) = [ratio(sum(t[j, h] for h in hs), hh, ww) for j in (0, 1)]
            lim = 0.15 * np.median(n0[1][n0[1] > 0])
            w = np.clip(G(cv2.erode((n0.min(0) > lim).astype("f4"), np.ones((9, 9))), 8) * 2 - 1, 0, 1)
            return c0 * w + c1 * (1 - w), n1

        Z = 1
        t = run(1)
        c, f50 = resolution(*[build(t, 1, (h,))[0][1] for h in (0, 1)])
        if (
            c[19] > 0.5 and len(use) >= 150 and v.ch == 1
        ):  # real detail right at the pixel limit -> the camera undersamples
            Z = 2
            say("  fine detail reaches the pixel limit: using 2x drizzle")
            t = run(2)
            c, f50 = resolution(*[build(t, 2, (h,))[0][1] for h in (0, 1)])
        img, cov = build(t, Z)
        valid = (cov.min(0) > 0.1 * np.median(cov[1][cov[1] > 0])).astype("u1")
        valid = cv2.erode(
            cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((5, 5))), np.ones((9 * Z, 9 * Z)), borderValue=0
        )
        img = align_colour(img, 1.2 * Z, 6 * Z, 10 * Z)
        return dict(
            c=img,
            valid=valid,
            clip=clipped(img, valid > 0, Z),
            Z=Z,
            f50=f50,
            frames=len(use),
            colour=v.bayer != "MONO",
            compressed=v.kind == "cv",
        )
    finally:
        global F
        F = None
        fr = None
        try:
            _shm.close()
        except Exception:
            pass
        try:
            S.close()
        except BufferError:
            pass
        S.unlink()


def lum(c):
    """Brightness image and white-balanced colour planes."""
    s = c[1] > np.percentile(c[1], 60)
    g = [np.median(c[1][s]) / max(np.median(x[s]), 1e-3) for x in c]
    return 0.25 * c[0] * g[0] + 0.5 * c[1] + 0.25 * c[2] * g[2], np.array([x * k for x, k in zip(c, g)])


def clipped(c, V, Z):  # soft mask of overexposed areas, recognised by a flat plateau at the top
    o = np.zeros(c[0].shape, "u1")
    for x in c:
        t = np.percentile(x[V], 99.9)
        h = (x > 0.95 * t) & V
        if h.sum() > 0.004 * V.sum():
            o |= (x > 0.9 * t) & V
    return np.clip(G(cv2.dilate(o, np.ones((9 * Z, 9 * Z))).astype("f4"), 4 * Z) * 1.3, 0, 1)


def find_haze(L, V, Z):
    """Stray light around the Moon in phone-through-eyepiece video. Returns (Moon mask, haze brightness everywhere, fade), or None if the sky is dark."""
    sm = G(L, 2 * Z)
    hi = np.percentile(L[V], 99)
    q = np.clip(sm / hi * 255, 0, 255).astype("u1")
    T = cv2.threshold(q[V][None], 0, 255, cv2.THRESH_OTSU)[0]
    n, lb, st, _ = cv2.connectedComponentsWithStats(((q > T) & V).astype("u1"))
    if n < 2:
        return None
    m = (lb == 1 + st[1:, 4].argmax()).astype("u1")
    n, lb, st, _ = cv2.connectedComponentsWithStats(1 - m)
    b = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]])
    m = np.where(np.isin(lb, b[b > 0]), 0, 1).astype("u1")  # fill dark seas
    d = cv2.distanceTransform(1 - m, 2, 5)
    out = V & (d > 14 * Z)
    if out.mean() < 0.02 or np.median(sm[out]) < 0.06 * hi or np.median(sm[out]) > 0.6 * np.median(sm[m > 0]):
        return None
    k = 8
    sz = L.shape[::-1]
    f = lambda x: cv2.resize(x.astype("f4"), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    a, w = f(np.where(out, L, 0)), f(out)
    h = np.zeros_like(a)
    c = h.copy()
    for t in (4 * Z, 12 * Z, 40 * Z):
        z = np.clip(G(w, t) * 6, 0, 1) * (1 - c)
        h += z * G(a, t) / np.maximum(G(w, t), 1e-6)
        c += z  # nearest sky wins
    h = cv2.resize(
        G(np.where(c > 0.01, h / np.maximum(c, 0.01), np.median(sm[out])).astype("f4"), 3 * Z),
        sz,
        interpolation=cv2.INTER_CUBIC,
    )
    # sunlit limb = steep edge: cut close. Shadow edge = gentle: keep whatever is still brighter than the haze
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")) & cv2.erode(
        V.astype("u1"), np.ones((9, 9)), borderValue=0
    )
    g = (
        np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=0.125))
        * Z
        / hi
    )
    w = e.astype("f4")
    st_ = cv2.resize(G(f(g * w), 4 * Z) / np.maximum(G(f(w), 4 * Z), 1e-4), sz)
    limb = np.clip((st_ - 0.017) / 0.006, 0, 1)
    x = np.clip(((sm - h) / hi - 0.03) / 0.09, 0, 1)
    x = x * x * (3 - 2 * x)
    soft = np.maximum(m, x * np.clip(2 - d / (30 * Z), 0, 1))
    di = cv2.distanceTransform(m, 2, 5)
    hard = np.clip((di - d) / (3.0 * Z) - 0.3, 0, 1)
    return m > 0, h, G((limb * hard + (1 - limb) * soft).astype("f4"), 0.7 * Z)


def finish_moon(r, sharpen):
    """Remove sky light, sharpen, and set tones and colours. Returns the pictures by file name ending."""
    L, c = lum(r["c"])
    V = r["valid"] > 0
    Z = r["Z"]
    hi = np.percentile(L[V], 99)
    sm = G(L, 3 * Z)
    yy, xx = np.mgrid[: L.shape[0], : L.shape[1]].astype("f4")
    low = np.percentile(sm[V], 1)
    dark = (sm < low + 0.14 * (hi - low)) & V
    dt = np.abs(G(L, Z) - G(L, 5 * Z)) / hi  # sky = dark, smooth and different from the Moon
    has_sky = low < 0.5 * hi and dark.mean() > 0.01 and np.median(dt[dark]) < 0.25 * np.median(dt[V & ~dark])
    moon = V & ~dark if has_sky else V.copy()
    n, lb, st, _ = cv2.connectedComponentsWithStats(moon.astype("u1"))
    moon = lb == 1 + st[1:, 4].argmax()
    d = cv2.distanceTransform((~moon).astype("u1"), 2, 5)
    far = V & dark & (d > 10 * Z) & (d < 220 * Z)
    has_sky = has_sky and far.mean() > 0.005
    sky = np.zeros_like(L)
    if has_sky:  # twilight (tilted plane) plus the glow that fades away from the limb
        ys, xs = np.nonzero(far)
        k = slice(None, None, max(1, len(ys) // 20000))
        ys, xs = ys[k], xs[k]
        q = sm[ys, xs]
        basis = lambda y, x, e: np.stack(
            [np.ones_like(e), x / 1e3, y / 1e3, np.exp(-e / (25 * Z)), np.exp(-e / (80 * Z))], -1
        )
        X = basis(ys, xs, d[ys, xs])
        w = np.ones(len(ys), bool)
        for _ in range(6):
            p = np.linalg.lstsq(X[w], q[w], rcond=None)[0]
            e = q - X @ p
            w = e < max(1.5 * e[w].std(), 0.3)
        sky = np.clip(basis(yy, xx, d) @ p, q[w].min(), q[w].max()).astype("f4") + max(0.8, 1.3 * e[w].std())
    hz = find_haze(L, V, Z) if r.get("compressed") else None
    if hz:
        moon, sky, fade = hz
        has_sky = False
        say("  hazy sky: removing stray light, no mineral picture (its colours would not be real)")
    D0 = np.maximum(L - sky, 0) * (fade if hz else 1)
    D0 = np.where(V, D0, cv2.dilate(D0 * V, np.ones((9, 9)))).astype("f4")
    if has_sky:  # leftover glow beside the sharp sunlit limb (never on the shadow side): look 8 px inside the nearest edge
        q = G(d, 2 * Z)
        gx, gy = cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(q, cv2.CV_32F, 0, 1, ksize=3)
        g = np.hypot(gx, gy) + 1e-3
        inside = (
            cv2.remap(sm.astype("f4"), xx - gx / g * (d + 8 * Z), yy - gy / g * (d + 8 * Z), 1, borderMode=1)
            / hi
        )
        D0 = (
            D0
            * (
                1
                - np.clip(G(np.clip((inside - 0.4) / 0.15, 0, 1), 3 * Z), 0, 1)
                * np.clip((d - 1.5 * Z) / (2 * Z), 0, 1)
            )
        ).astype("f4")
    s = float(np.clip(0.52 / r["f50"], 1.1, 2.6))
    D = deconvolve(D0, s, max(1, int(20 * sharpen)), 3) if sharpen > 0 else D0
    m = (np.clip((G(D0, 3) - 2) / 8, 0, 1) * V).astype("f4")
    lo = G(D * m, 30 * Z**0.5) / np.maximum(G(m, 30 * Z**0.5), 0.03)
    D = D + 0.38 * min(sharpen, 1.5) * (D - lo) * m
    x = np.maximum(D - 1.5, 0) / np.percentile(D[moon], 99.7)
    x = x**0.75
    k = 0.8
    x = np.where(x > k, k + (1 - k) * np.tanh((x - k) / (1 - k)), x)
    if has_sky:
        x = x * np.clip(
            G(
                cv2.dilate(
                    (moon | (G(D0, 2 * Z) > 0.015 * hi)).astype("u1") * (d < 60 * Z).astype("u1"),
                    np.ones((41, 41)),
                ).astype("f4"),
                10,
            )
            * 2
            - 0.5,
            0,
            1,
        )
    if hz:
        x = x * fade
    x = (x * cv2.erode(V.astype("u1"), np.ones((3, 3)), borderValue=0)).astype("f4")
    out = {"": np.dstack([x] * 3)}
    if r["colour"]:
        w = cv2.erode(moon.astype("u1"), np.ones((5, 5))).astype("f4")
        q = []
        Ls = np.maximum(L - sky, 0) * w
        for y in c:
            q.append(np.log((G(np.maximum(y - sky, 0) * w, 2 * Z) + 1) / (G(Ls, 2 * Z) + 1)))
        good = moon & (r["clip"] < 0.05)
        good = good if good.any() else moon
        q = np.array(
            [(z - np.median(z[good])) * np.clip(G(w, 3 * Z) * 2 - 1, 0, 1) * (1 - r["clip"]) for z in q]
        )  # no invented colour where the video is overexposed
        for nm, sat in (("_colour", 1.6), ("_mineral", 7))[: 1 if hz else 2]:
            e = np.exp(np.clip(np.array([G(z, 0.5 + sat / 4) for z in q]) * sat, -0.7, 0.7))
            Y = 0.3 * e[0] + 0.59 * e[1] + 0.11 * e[2]
            out[nm] = np.dstack([x * e[i] / Y for i in (0, 1, 2)])
    ys, xs = np.nonzero(
        V
        if not (has_sky or hz)
        else cv2.dilate(((moon & V) | (G(x, 2) > 0.03)).astype("u1"), np.ones((60 * Z + 1,) * 2))
        & V.astype("u1")
    )
    return {k: z[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] for k, z in out.items()}


def mosaic(rs, names):
    """Join overlapping Moon stacks; returns one stack-like result."""
    Zm = min(r["Z"] for r in rs)
    P = []
    for r in rs:
        c, V, K = r["c"], r["valid"], r["clip"]
        if r["Z"] > Zm:
            K = cv2.resize(K, None, fx=0.5, fy=0.5)
            c = np.array([cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in c])
            V = cv2.resize(V, None, fx=0.5, fy=0.5, interpolation=0)
        L = lum(c)[0]
        u = np.clip(128 + (G(L, 1.2 * Zm) - G(L, 15 * Zm)) * 4, 0, 255).astype("u1")
        P.append(
            (np.concatenate([c, K[None]]), V, L)
            + cv2.SIFT_create(6000, contrastThreshold=0.01).detectAndCompute(u, V)
        )
    n = len(P)
    E = {}
    for i in range(n):
        for j in range(i):
            m = [
                a
                for a, b in cv2.BFMatcher().knnMatch(P[i][4], P[j][4], k=2)
                if a.distance < 0.75 * b.distance
            ]
            if len(m) < 12:
                continue
            A, inl = cv2.estimateAffine2D(
                np.float32([P[i][3][q.queryIdx].pt for q in m]),
                np.float32([P[j][3][q.trainIdx].pt for q in m]),
                ransacReprojThreshold=2.5,
                maxIters=20000,
            )
            if A is not None and inl.sum() >= 25 and 0.7 < np.linalg.det(A[:, :2]) ** 0.5 < 1.4:
                E[i, j] = (int(inl.sum()), np.vstack([A, [0, 0, 1]]))
    root = int(np.argmax([sum(e[0] for k, e in E.items() if i in k) for i in range(n)]))
    T = {root: np.eye(3)}
    order = [root]
    while True:
        c = [
            (e[0], i, j, e[1]) if j in T else (e[0], j, i, np.linalg.inv(e[1]))
            for (i, j), e in E.items()
            if (i in T) != (j in T)
        ]
        if not c:
            break
        k, i, j, A = max(c, key=lambda q: q[0])
        T[i] = T[j] @ A
        order.append(i)
        say(f"  {names[i]} joins {names[j]} ({k} matching details)")
    for i in range(n):
        if i not in T:
            say(f"  {names[i]} does not overlap the others, so it is left out of the mosaic")
    if len(order) < 2:
        return None
    cor = np.hstack(
        [T[i] @ np.float64([[0, w, 0, w], [0, 0, h, h], [1] * 4]) for i in order for h, w in [P[i][1].shape]]
    )[:2]
    mn = np.floor(cor.min(1))
    sz = tuple(int(q) for q in np.ceil(cor.max(1)) - mn)
    O = np.float64([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]])
    W_ = lambda x, i, f: cv2.warpPerspective(x, O @ T[i], sz, flags=f)
    M = np.array([W_(x, root, 2) for x in P[root][0]])
    C = W_(P[root][1], root, 0)
    gy, gx = np.mgrid[: sz[1], : sz[0]].astype("f4")
    for i in order[1:]:
        x = np.array([W_(q, i, 2) for q in P[i][0]])
        V = W_(P[i][1], i, 0)
        ov = (C > 0) & (V > 0)
        e = ov.astype("f4")
        den = G(e, 30) + 0.02
        fl = cv2.calcOpticalFlowFarneback(
            *[np.clip(128 + (G(q, 1) - G(q, 12)) * 4, 0, 255).astype("u1") for q in (M[1], x[1])],
            None,
            0.5,
            4,
            41,
            5,
            7,
            1.5,
            0,
        )
        fl = [G(np.clip(fl[..., k], -4, 4) * e, 30) / den for k in (0, 1)]
        dn = cv2.distanceTransform(V, 2, 5)
        do = cv2.distanceTransform(C, 2, 5)
        w = np.where(V > 0, np.where(C > 0, np.clip((dn - do) / 80 + 0.5, 0, 1), 1), 0).astype("f4")
        M[3] = M[3] * (1 - w) + x[3] * w
        for k in range(3):
            y = cv2.remap(x[k], gx + fl[0], gy + fl[1], 2)
            a, b = G(y, 6), G(M[k], 6)
            s = ov & (a < 200) & (b < 200)
            g, o = np.polyfit(a[s][::7], b[s][::7], 1)
            M[k] = M[k] * (1 - w) + (g * y + o) * w
        C = ((C > 0) | (V > 0)).astype("u1")
    return dict(
        c=M[:3],
        clip=np.clip(M[3], 0, 1),
        valid=C,
        Z=Zm,
        f50=float(np.mean([rs[i]["f50"] * (2 if rs[i]["Z"] > Zm else 1) for i in order])),
        frames=sum(rs[i]["frames"] for i in order),
        colour=all(r["colour"] for r in rs),
        compressed=all(r.get("compressed") for r in rs),
    )


# ------------------------------------------------------------------ planets
PZ, NB = 2, 5
ROT = 360 / (9.925 * 3600)  # Jupiter, degrees per second


def pinit(n, bayer):
    """Prepare a helper process for planet crops of n x n pixels."""
    global PN, PW, PX, PY, PCH, BAY
    cv2.setNumThreads(1)
    PN, BAY = n, bayer
    PY, PX = np.mgrid[:n, :n].astype("f4")
    PW = np.clip((n / 2 - 8 - np.hypot(PX - n / 2, PY - n / 2)) / 12, 0, 1).astype("f4")
    PCH = plane_map(bayer, n, n) if bayer not in ("RGB", "MONO") else 1


def cut(f, n, bayer, scale):  # locate the planet and crop, keeping the colour mosaic in phase
    """Find the planet in a frame and crop it. Returns the crop and its sharpness."""
    m = mono_of(f, bayer) * np.float32(scale)
    s = G(cv2.resize(m, None, fx=0.25, fy=0.25, interpolation=3), 1.5)
    s = s - np.median(s)
    s[s < 0.3 * s.max()] = 0
    t = s.sum()
    if t <= 0:
        return None
    x = (s.sum(0) * np.arange(s.shape[1])).sum() / t * 4 + 1.5
    y = (s.sum(1) * np.arange(s.shape[0])).sum() / t * 4 + 1.5
    X, Y = int((x - n / 2) // 2 * 2), int((y - n / 2) // 2 * 2)
    h, w = m.shape
    if min(x, y, w - x, h - y) < n * 0.3:
        return None  # planet partly out of frame
    q = (max(0, -Y), max(0, Y + n - h), max(0, -X), max(0, X + n - w))
    c = f[max(Y, 0) : Y + n, max(X, 0) : X + n]
    if any(q):
        c = np.pad(c, ((q[0], q[1]), (q[2], q[3])) + ((0, 0),) * (f.ndim - 2), mode="reflect")
    c = c.astype("f4") * np.float32(scale)
    k = mono_of(c, bayer)
    k = k - np.median(k[:8])
    d = G(k, 1.5) - G(k, 4)
    return c, float((d * PW).std() / max(k.mean(), 1e-3))


def spec(m):
    """Spectrum of the planet's detail, for alignment."""
    return np.fft.rfft2((G(m, 1.2) - G(m, 12)) * PW)


def pshift(a):
    """Shift of one planet crop against the reference."""
    c, S = a
    q = np.fft.fftshift(np.fft.irfft2(spec(mono_of(c, BAY)) * S.conj())).astype("f4")
    y, x = np.unravel_index(q.argmax(), q.shape)
    y = np.clip(y, 1, PN - 2)
    x = np.clip(x, 1, PN - 2)
    f = lambda l, m, r: 0.5 * (l - r) / (l - 2 * m + r - 1e-12)
    return x + f(q[y, x - 1], q[y, x], q[y, x + 1]) - PN // 2, y + f(
        q[y - 1, x], q[y, x], q[y + 1, x]
    ) - PN // 2


def move(m, d):
    """Shift a planet crop by d."""
    return cv2.warpAffine(m, np.float64([[1, 0, d[0]], [0, 1, d[1]]]), (PN, PN), flags=2 | 16, borderMode=1)


def pdriz(a):
    """Drop planet crops onto a finer grid, kept apart by time slice and by half."""
    C, D, T = a
    M = PN * PN * PZ * PZ
    o = np.zeros((NB, 2, 2, 3 * M), "f4")
    for i, (c, d, t) in enumerate(zip(C, D, T)):
        u = np.rint((PX - d[0]) * PZ).astype("i4")
        w = np.rint((PY - d[1]) * PZ).astype("i4")
        ok = (u >= 0) & (w >= 0) & (u < PN * PZ) & (w < PN * PZ)
        ix = w * PN * PZ + u
        (s, n), _ = splat(ix, c, ok, M, PCH)
        o[t, i % 2, 0] += s
        o[t, i % 2, 1] += n
    return o


def stack_planet(v, scale, size, keep):
    """Grade, align and stack a planet video."""
    n = int(np.clip(np.ceil(size * 2.6 / 32) * 32, 160, 512))
    pinit(n, v.bayer)
    R_ = []
    B = 48
    step = max(1, int(np.ceil(v.n * n * n * 4 * v.ch / (free_ram() * 0.4))))
    ids = np.arange(0, v.n, step)
    with ThreadPoolExecutor(WORKERS) as ex:  # threads: numpy and OpenCV release the GIL here
        buf = []
        for j, f in v.frames(ids):
            buf.append(ex.submit(cut, f, n, v.bayer, scale))
            if len(buf) >= B:
                R_ += [q.result() for q in buf[: B // 2]]
                buf = buf[B // 2 :]
        R_ += [q.result() for q in buf]
    ok = [i for i, q in enumerate(R_) if q]
    if len(ok) < 20:
        raise ValueError("planet not found in enough frames")
    C = [R_[i][0] for i in ok]
    q = np.array([R_[i][1] for i in ok])
    o = np.argsort(-q)
    use = o[: max(20, int(len(o) * keep))]
    say(f"  read {len(R_)} frames, planet found in {len(ok)}, keeping the best {len(use)}")
    ref = mono_of(C[o[0]], v.bayer)
    with Pool(WORKERS, pinit, (n, v.bayer)) as pool:
        for _ in range(4):
            top = o[: max(20, min(500, len(o) // 20))]
            S = spec(ref)
            d = pool.map(pshift, [(C[k], S) for k in top], chunksize=8)
            ref = np.mean([move(mono_of(C[k], v.bayer), e) for k, e in zip(top, d)], 0).astype("f4")
            m = ref - np.median(ref[:8])
            m = (m > 0.3 * m.max()).astype("f4")
            ref = move(ref, ((m * PX).sum() / m.sum() - n / 2, (m * PY).sum() / m.sum() - n / 2))
        S = spec(ref)
        d = np.array(pool.map(pshift, [(C[k], S) for k in use], chunksize=8))
        tb = np.array([ok[k] * NB // len(R_) for k in use])
        t = 0
        J = max(1, min(WORKERS * 2, len(use) // 4))  # at least 4 frames per job, so both half-stacks get some
        for x in pool.imap_unordered(
            pdriz, [([C[k] for k in use[i::J]], d[i::J], tb[i::J]) for i in range(J)]
        ):
            t = t + x
    if v.bayer == "MONO":
        M = n * n * PZ * PZ
        t = np.concatenate([t[..., M : 2 * M]] * 3, -1)
    return dict(t=t, n=n * PZ, start=v.start, end=v.end, frames=len(use), colour=v.bayer != "MONO")


def pbuild(t, n):  # one planet accumulator -> centred, colour-aligned, sky-free
    s, w = t[0].reshape(3, n, n), t[1].reshape(3, n, n)
    c = np.array([G(x, 0.8) / np.maximum(G(m, 0.8), 1e-3) for x, m in zip(s, w)])
    c = np.array([x - np.median(x[:20]) for x in c], "f4")
    c = align_colour(c, 2, 14, 12)
    q = G(c.mean(0), 1.5)
    m = q > 0.4 * np.percentile(q, 99.5)
    yy, xx = np.mgrid[:n, :n]
    x, y = xx[m].mean(), yy[m].mean()
    return np.array(
        [cv2.warpAffine(k, np.float64([[1, 0, n / 2 - x], [0, 1, n / 2 - y]]), (n, n), flags=2) for k in c]
    )


def ellipse(L):
    """Radius of the planet's disc."""
    m = (G(L, 1.5) > 0.4 * np.percentile(L, 99.5)).astype("u1")
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _, d, _ = cv2.fitEllipse(max(c, key=len))
    return max(d) / 2


def turn(c, an):
    """Rotate a picture by an angle in degrees."""
    n = c.shape[1]
    M = cv2.getRotationMatrix2D((n / 2, n / 2), an, 1)
    return np.array([cv2.warpAffine(z.astype("f4"), M, (n, n), flags=2) for z in c])


def belt_angle(L, a):
    """Angle that makes Jupiter's belts horizontal."""
    n = len(L)
    b = G(L, 2) - G(L, 14)
    k = int(0.55 * a)
    s = slice(n // 2 - k, n // 2 + k)
    return max((np.var(turn(b[None], t)[0][s, s].mean(1)), t) for t in np.arange(-90, 90, 1.0))[1]


def spin(c, a, dl):  # rotate cloud detail by dl degrees of longitude on the flattened globe
    n = c.shape[1]
    yy, xx = np.mgrid[:n, :n].astype("f4")
    u, v = xx - n / 2, yy - n / 2
    b = 0.935 * a
    h = a * np.sqrt(np.clip(1 - (v / b) ** 2, 0, 1))
    q = np.clip(u / np.maximum(h, 1), -1, 1)
    f = np.clip((0.95 - np.abs(q)) / 0.15, 0, 1) * (np.abs(v) < 0.97 * b)
    X = (xx + h * (np.sin(np.clip(np.arcsin(q) + np.radians(dl), -np.pi / 2, np.pi / 2)) - q) * f).astype(
        "f4"
    )
    return np.array([cv2.remap(k.astype("f4"), X, yy, 2) for k in c])


def shading(c, a):  # everything that does NOT rotate: belts and limb darkening
    n = c.shape[1]
    yy, xx = np.mgrid[:n, :n].astype("f4")
    v = np.abs(yy - n / 2) / (a * 0.935)
    h = a * np.sqrt(np.clip(1 - v**2, 0, 1))
    q = np.abs(xx - n / 2) / np.maximum(h, 1)
    g = np.arange(0, 1.6, 0.02)
    o = []
    m = (q < 0.97).astype("f4")
    for z in c:
        p = np.array(
            [np.median(z[s]) if (s := (q >= k - 0.02) & (q < k + 0.04) & (v < 0.6)).any() else 1 for k in g]
        )
        w = np.hanning(9)
        p = np.convolve(np.pad(p, 4, "edge"), w / w.sum(), "same")[4:-4]
        P = np.interp(q, g, p)
        P = np.maximum(P, 0.05 * P.max()).astype("f4")
        o.append(G(z / P * m, 30, 0.6) / np.maximum(G(m, 30, 0.6), 0.05) * P)
    return np.array(o)


def combine_planet(rs, jupiter):
    """Combine planet videos. Corrects Jupiter's rotation if that makes early and late frames match better."""
    n = max(r["n"] for r in rs)
    I = []
    for r in rs:
        for k in range(NB):
            w = float(r["t"][k, :, 1].sum())
            if w < 1:
                continue
            I.append(
                (
                    r,
                    k,
                    w,
                    (r["start"] + (k + 0.5) / NB * (r["end"] - r["start"]))
                    if r["start"] and r["end"]
                    else None,
                )
            )
    big = [pbuild(r["t"].sum((0, 1)), r["n"]) for r in rs]
    fitn = lambda c: np.array([np.pad(z, (n - c.shape[1]) // 2) for z in c]) if c.shape[1] < n else c
    big = [fitn(c) for c in big]
    rad = [ellipse(c.mean(0)) for c in big]
    keepv = [i for i in range(len(rs)) if abs(rad[i] / rad[0] - 1) < 0.04]
    for i in range(len(rs)):
        if i not in keepv:
            say(f"  video {i + 1} is at a different magnification, so it is left out of the combined picture")
    a = float(np.mean([rad[i] for i in keepv]))
    half = [sum(fitn(pbuild(rs[i]["t"][:, h].sum(0), rs[i]["n"])) for i in keepv) for h in (0, 1)]
    _, f50 = resolution(half[0][1], half[1][1])
    ang = [0.0] * len(rs)  # field rotation between videos
    for i in keepv[1:]:
        s = [
            np.clip(G(big[j].mean(0), 1.5) / np.percentile(big[j].mean(0), 99.5), 0, 1.2).astype("f4")
            for j in (keepv[0], i)
        ]
        try:
            _, M = cv2.findTransformECC(
                s[0], s[1], np.eye(2, 3, dtype="f4"), cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), None, 5
            )
            t = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            ang[i] = float(t) if abs(t) < 25 else 0.0
        except cv2.error:
            pass
    norm = lambda c: (
        c
        / np.maximum(
            c[:, n // 2 - 20 : n // 2 + 20, n // 2 - 20 : n // 2 + 20].mean((1, 2), keepdims=True), 1e-3
        )
        * 100
    )
    simple = sum(norm(turn(big[i], ang[i])) * rs[i]["frames"] for i in keepv) / sum(
        rs[i]["frames"] for i in keepv
    )
    I = [q for q in I if any(q[0] is rs[i] for i in keepv)]
    if (
        jupiter
        and len(I) >= 4
        and all(q[3] for q in I)
        and max(q[3] for q in I) - min(q[3] for q in I) < 3600
    ):
        tilt = belt_angle(simple.mean(0), a)
        idx = {id(rs[i]): ang[i] for i in keepv}
        with ThreadPoolExecutor(WORKERS) as ex:
            C = np.array(
                list(
                    ex.map(
                        lambda q: norm(
                            turn(fitn(pbuild(q[0]["t"][q[1]].sum(0), q[0]["n"])), idx[id(q[0])] + tilt)
                        ),
                        I,
                    )
                )
            )
        o = np.argsort([q[3] for q in I])
        C = C[o]
        T = np.array([I[k][3] for k in o])
        W_ = np.array([I[k][2] for k in o])
        T0_ = T.mean()
        w = W_ / W_.sum()
        S = shading((C * w[:, None, None, None]).sum(0), a)
        k = int(0.62 * a)
        s = slice(n // 2 - k, n // 2 + k)
        hf = len(T) // 2
        fine = lambda L: G(L, 2.2) - G(L, 9)

        def go(rate):
            return np.array([spin(c - S, a, rate * ROT * (t - T0_)) for c, t in zip(C, T)])

        def match(rate):
            D = go(rate).mean(1)
            f = [
                fine((D[i] * W_[i, None, None]).sum(0) / W_[i].sum())[s, s].ravel()
                for i in (slice(0, hf), slice(hf, None))
            ]
            return float(np.corrcoef(*f)[0, 1])

        with ThreadPoolExecutor(3) as ex:
            m = dict(zip((-1, 0, 1), ex.map(match, (-1, 0, 1))))
        rate = max(m, key=m.get)
        say(
            f"  Jupiter's rotation: early/late match {m[0]:.2f} uncorrected, {m[rate]:.2f} corrected"
            if rate
            else "  rotation correction gave no improvement, not used"
        )
        if rate:
            simple = S + (go(rate) * w[:, None, None, None]).sum(0)
        else:
            simple = turn(simple, tilt)
    return dict(S=simple, f50=f50, a=a, colour=rs[0]["colour"], jupiter=jupiter)


def finish_planet(r, sharpen, saturn):
    """Sharpen and colour a planet picture."""
    c = r["S"]
    n = c.shape[1]
    L = np.maximum(c.mean(0), 0)
    s = float(np.clip(0.88 / r["f50"], 3.0, 4.3 if saturn else 5.5))
    X = deconvolve(L, s, max(1, int(45 * sharpen)), 2) if sharpen > 0 else L
    hi = np.percentile(L, 99)
    m = L > 0.12 * hi
    k = []
    gain, sat = (
        ((1.08, 1.0, 0.74), 1.5)
        if saturn
        else ((1.06, 1.0, 0.84), 2.2)
        if r["jupiter"]
        else ((1.0, 1.0, 1.0), 1.5)
    )
    for x, g in zip(c, gain):
        q = (G(np.maximum(x, 0), 4) + 0.5) / (G(L, 4) + 0.5)
        k.append(g * (q / np.median(q[L > 0.5 * hi])) ** sat)
    k = np.array(k)
    k = 1 + (k - 1) * np.clip(L / (0.15 * hi), 0, 1)
    k /= k.mean(0)
    x = np.clip((X - 0.012 * X.max()) / np.percentile(X[m], 99.6), 0, None) ** (0.8 if saturn else 1)
    x = np.where(x > 0.85, 0.85 + 0.15 * np.tanh((x - 0.85) / 0.15), x)
    out = np.dstack([x * (k[i] if r["colour"] else 1) for i in range(3)])
    w = int(min(n / 2, r["a"] * (2.9 if saturn else 1.45)))
    out = out[n // 2 - w : n // 2 + w, n // 2 - w : n // 2 + w]
    z = max(1, round(1000 / (2 * w)))
    return {"": cv2.resize(out.astype("f4"), None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)}


# ------------------------------------------------------------------ main
def imwrite(p, x):
    """Write an image, also to folders with non-English names."""
    ok, b = cv2.imencode(os.path.splitext(p)[1], x)
    if not ok:
        raise IOError("could not encode " + p)
    b.tofile(p)  # copes with non-English folder names


def save(folder, name, imgs):
    """Save the pictures without overwriting earlier ones."""
    os.makedirs(folder, exist_ok=True)
    base = name
    i = 2
    while os.path.exists(os.path.join(folder, name + ".png")):
        name = f"{base}_{i}"
        i += 1
    for k, x in imgs.items():
        x = np.clip(x[..., ::-1], 0, 1)
        p = os.path.join(folder, name + k)
        imwrite(p + ".png", (x * 255 + 0.5).astype("u1"))
        imwrite(p + "_16bit.tif", (x * 65535 + 0.5).astype("u2"))
        say("  saved", p + ".png")


def main():
    """Read the command line and process every video."""
    ap = argparse.ArgumentParser(description="Stack and sharpen Moon and planet videos.")
    ap.add_argument("videos", nargs="+")
    ap.add_argument(
        "--join",
        action="store_true",
        help="also join the videos: Moon mosaic, or one combined planet picture",
    )
    ap.add_argument("--type", choices=["moon", "planet"])
    ap.add_argument("--sharpen", type=float, default=1.0, help="0 = none, 1 = normal, 2 = strong")
    ap.add_argument("--bayer", type=str.upper, choices=["RGGB", "GRBG", "GBRG", "BGGR", "MONO"])
    ap.add_argument(
        "--keep",
        type=float,
        default=None,
        help="percent of frames used for the sharpest areas (default 35 Moon, 25 planets)",
    )
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.keep is not None and not 1 <= a.keep <= 100:
        ap.error("--keep must be between 1 and 100")
    if not 0 <= a.sharpen <= 4:
        ap.error("--sharpen must be between 0 and 4")
    folder = a.out or os.path.join(os.path.dirname(os.path.abspath(a.videos[0])), "Stacked")
    done = {"moon": [], "planet": []}
    bad = 0
    for p in a.videos:
        nm = os.path.splitext(os.path.basename(p))[0]
        say(nm)
        try:
            v = Video(p, a.bayer)
            scale, box, size = survey(v)
            kind = a.type or ("planet" if size < 300 and size < 0.5 * min(v.w, v.h) or size < 110 else "moon")
            low = nm.lower()
            say(f"  {v.n} frames, {v.w}x{v.h}, {v.bayer}, looks like: {kind}")
            if v.guess:
                say("  colour pattern unknown, assuming RGGB (use --bayer if colours look wrong)")
            if v.kind == "cv":
                say("  compressed video: expect less detail than from RAW")
            if kind == "moon" and v.kind == "cv" and min(v.w, v.h) >= 1600:
                if fine_detail(v, box)[12:17].mean() < 0.8:
                    v.shrink()
                    box = [q / 2 for q in box]
                    say("  4K video without 4K detail: working at half size")
                else:
                    say("  real 4K detail found: working at full size")
            if kind == "moon":
                r = stack_moon(v, scale, box, (a.keep or 35) / 100)
                save(folder, nm, finish_moon(r, a.sharpen))
            else:
                r = stack_planet(v, scale, size, (a.keep or 25) / 100)
                r["name"] = (
                    "jupiter"
                    if "jup" in low
                    else "saturn"
                    if "sat" in low or "saturn" in os.path.abspath(p).lower()
                    else ""
                )
                save(
                    folder,
                    nm,
                    finish_planet(
                        combine_planet([r], r["name"] == "jupiter"), a.sharpen, r["name"] == "saturn"
                    ),
                )
            done[kind].append((nm, r))
        except Exception as e:
            bad += 1
            say("  SKIPPED:", e if isinstance(e, ValueError) else repr(e))
    if a.join:
        try:
            if len(done["moon"]) > 1:
                say("Joining Moon videos")
                r = mosaic([q[1] for q in done["moon"]], [q[0] for q in done["moon"]])
                if r:
                    save(folder, "Moon_mosaic", finish_moon(r, a.sharpen))
            for t in ("jupiter", "saturn", ""):
                g = [q[1] for q in done["planet"] if q[1]["name"] == t]
                if len(g) > 1:
                    say("Combining planet videos")
                    save(
                        folder,
                        (t or "planet").capitalize() + "_combined",
                        finish_planet(combine_planet(g, t == "jupiter"), a.sharpen, t == "saturn"),
                    )
        except Exception as e:
            bad += 1
            say("  JOIN FAILED:", repr(e))
    say("Finished." if not bad else f"Finished, with {bad} problem(s) - see above.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
