"""Synthetic card-detection dataset (YOLO pose, 4 corners TL,TR,BR,BL of the upright card)."""
import glob, math, os, random, sys
import cv2
import numpy as np
from multiprocessing import Pool

R = os.environ.get("WORK_DIR", "work")
CARDS = sorted(glob.glob(f"{R}/assets/cards/*.jpg"))
TEXTURES = sorted(glob.glob(f"{R}/assets/textures/*.jpg"))
CARD_RATIO = 88 / 63
WORDS = ["POKEMON", "GEM MT", "10", "PSA", "CHARIZARD", "2023", "JAPANESE", "FA/PIKACHU", "MINT 9", "BGS", "CGC", "#199", "SPECIAL ART RARE", "EN", "SV3.5", "PRISTINE"]


def rr_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(m, (cx, cy), r, 255, -1)
    return cv2.GaussianBlur(m, (3, 3), 0)


def load_card(rng, w):
    img = cv2.imread(rng.choice(CARDS))
    h = int(w * CARD_RATIO)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    a = rr_mask(w, h, int(w * 0.045))
    if rng.random() < 0.3:
        img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.85, 1.1), beta=rng.uniform(-15, 15))
    return np.dstack([img, a])


def paste(obj, card, x, y):
    h, w = card.shape[:2]
    a = card[:, :, 3:4].astype(np.float32) / 255
    roi = obj[y:y + h, x:x + w]
    roi[:, :, :3] = (roi[:, :, :3] * (1 - a) + card[:, :, :3] * a).astype(np.uint8)
    roi[:, :, 3] = np.maximum(roi[:, :, 3], card[:, :, 3])


def glare(obj, rng, strength=None):
    h, w = obj.shape[:2]
    s = strength if strength is not None else rng.uniform(0.15, 0.7)
    ang = rng.uniform(0, math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * math.cos(ang) + yy * math.sin(ang)) / max(h, w)
    c = rng.uniform(0, 1)
    wd = rng.uniform(0.05, 0.3)
    band = np.exp(-((t - c) ** 2) / (2 * wd ** 2))
    band = (band * s)[:, :, None]
    obj[:, :, :3] = np.clip(obj[:, :, :3] * (1 - band) + 255 * band, 0, 255).astype(np.uint8)


def text_blob(img, rng, box):
    x0, y0, x1, y1 = box
    for i in range(rng.randint(1, 3)):
        cv2.putText(img, rng.choice(WORDS), (x0 + 10, y0 + 40 + i * 45), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.7, 1.2), (20, 20, 20), 2, cv2.LINE_AA)


def sleeve_obj(rng):
    w = rng.choice([420, 500])
    card = load_card(rng, w)
    pad = int(w * rng.uniform(0.02, 0.06))
    ch, cw = card.shape[:2]
    obj = np.zeros((ch + 2 * pad, cw + 2 * pad, 4), np.uint8)
    if rng.random() < 0.7:
        tint = np.array([rng.randint(200, 255)] * 3, np.uint8) if rng.random() < 0.6 else np.array([rng.randint(0, 255) for _ in range(3)], np.uint8)
        obj[:, :, :3] = tint
        obj[:, :, 3] = (rr_mask(obj.shape[1], obj.shape[0], int(w * 0.06)) * rng.uniform(0.25, 0.9)).astype(np.uint8)
    paste(obj, card, pad, pad)
    if rng.random() < 0.4:
        glare(obj, rng, rng.uniform(0.1, 0.45))
    return obj, [np.float32([[pad, pad], [pad + cw, pad], [pad + cw, pad + ch], [pad, pad + ch]])]


def slab_obj(rng):
    W, H = 760, 1280
    obj = np.zeros((H, W, 4), np.uint8)
    style = rng.random()
    col = (rng.randint(215, 245),) * 3 if style < 0.7 else (40, 40, 40)
    obj[:, :, :3] = col
    obj[:, :, 3] = (rr_mask(W, H, 30) * 0.93).astype(np.uint8)
    lab_h = rng.randint(190, 240)
    lab = (rng.choice([(240, 240, 240), (255, 255, 255), (30, 30, 200), (30, 30, 30), (200, 120, 30)]))
    cv2.rectangle(obj, (40, 40), (W - 40, 40 + lab_h), (*lab, 255), -1)
    cv2.rectangle(obj, (40, 40), (W - 40, 40 + lab_h), (120, 120, 120, 255), 2)
    if rng.random() < 0.6:
        cv2.rectangle(obj, (40, 40), (W - 40, 90), (30, 30, 200, 255), -1)
    text_blob(obj, rng, (40, 90, W - 40, 40 + lab_h))
    cw = rng.randint(610, 650)
    card = load_card(rng, cw)
    ch = card.shape[0]
    x = (W - cw) // 2 + rng.randint(-15, 15)
    y = 40 + lab_h + rng.randint(30, 60)
    ins = np.zeros((ch + 40, cw + 40, 4), np.uint8)
    ins[:, :, :3] = 25
    ins[:, :, 3] = 255
    paste(obj, ins, x - 20, y - 20) if rng.random() < 0.6 else None
    paste(obj, card, x, y)
    if rng.random() < 0.8:
        glare(obj, rng)
    return obj, [np.float32([[x, y], [x + cw, y], [x + cw, y + ch], [x, y + ch]])]


def toploader_obj(rng):
    cw = 520
    card = load_card(rng, cw)
    ch = card.shape[0]
    px, py = int(cw * rng.uniform(0.08, 0.14)), int(cw * rng.uniform(0.08, 0.16))
    obj = np.zeros((ch + 2 * py, cw + 2 * px, 4), np.uint8)
    obj[:, :, :3] = 235
    obj[:, :, 3] = (rr_mask(obj.shape[1], obj.shape[0], 14) * rng.uniform(0.2, 0.55)).astype(np.uint8)
    cv2.rectangle(obj, (3, 3), (obj.shape[1] - 4, obj.shape[0] - 4), (255, 255, 255, 200), 3)
    paste(obj, card, px, py)
    glare(obj, rng, rng.uniform(0.1, 0.5))
    return obj, [np.float32([[px, py], [px + cw, py], [px + cw, py + ch], [px, py + ch]])]


def binder_obj(rng):
    rows, cols = rng.choice([(2, 2), (3, 3), (3, 3), (3, 3), (3, 4), (2, 4), (4, 4), (1, 3), (2, 3)])
    cell_w = 330
    cell_h = int(cell_w * rng.uniform(1.4, 1.5))
    margin = rng.randint(25, 60)
    W, H = cols * cell_w + 2 * margin, rows * cell_h + 2 * margin
    page = np.zeros((H, W, 4), np.uint8)
    base = rng.choice([(25, 25, 25), (15, 15, 20), (240, 240, 240), (60, 40, 30), (90, 110, 160)])
    page[:, :, :3] = base
    page[:, :, 3] = 255
    quads = []
    fill = rng.uniform(0.6, 1.0)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = margin + c * cell_w, margin + r * cell_h
            cv2.rectangle(page, (x0 + 4, y0 + 4), (x0 + cell_w - 4, y0 + cell_h - 4), (200, 200, 205, 255), 2)
            if rng.random() > fill:
                continue
            cw = int((cell_w - 2 * rng.randint(12, 26)))
            card = load_card(rng, cw)
            ch = card.shape[0]
            if ch > cell_h - 16:
                card = cv2.resize(card, (int((cell_h - 20) / CARD_RATIO), cell_h - 20), interpolation=cv2.INTER_AREA)
                cw, ch = card.shape[1], card.shape[0]
            x = x0 + (cell_w - cw) // 2 + rng.randint(-6, 6)
            y = y0 + (cell_h - ch) // 2 + rng.randint(-8, 8)
            paste(page, card, x, y)
            quads.append(np.float32([[x, y], [x + cw, y], [x + cw, y + ch], [x, y + ch]]))
    veil = np.zeros_like(page)
    veil[:, :, :3] = 255
    veil[:, :, 3] = rng.randint(0, 40)
    page[:, :, :3] = (page[:, :, :3] * (1 - veil[:, :, 3:] / 255) + 255 * veil[:, :, 3:] / 255).astype(np.uint8)
    glare(page, rng, rng.uniform(0.1, 0.65))
    if rng.random() < 0.5:
        glare(page, rng, rng.uniform(0.1, 0.4))
    return page, quads


def back_obj(rng):
    w = 420
    h = int(w * CARD_RATIO)
    img = np.zeros((h, w, 4), np.uint8)
    img[:, :, :3] = (rng.randint(100, 200), rng.randint(40, 90), rng.randint(20, 60))
    cv2.circle(img, (w // 2, h // 2), w // 4, (240, 240, 240), -1)
    cv2.circle(img, (w // 2, h // 2), w // 12, (60, 60, 200), -1)
    img[:, :, 3] = rr_mask(w, h, int(w * 0.045))
    return img, []


def background(rng, W, H):
    k = rng.random()
    if k < 0.65:
        t = cv2.imread(rng.choice(TEXTURES))
        s = rng.uniform(0.6, 2.0) * max(W, H) / max(t.shape[:2])
        t = cv2.resize(t, None, fx=max(s, 0.3), fy=max(s, 0.3))
        if t.shape[0] < H or t.shape[1] < W:
            t = cv2.resize(t, (max(W, t.shape[1]), max(H, t.shape[0])))
        y, x = rng.randint(0, t.shape[0] - H), rng.randint(0, t.shape[1] - W)
        bg = t[y:y + H, x:x + W].copy()
        if rng.random() < 0.4:
            bg = cv2.convertScaleAbs(bg, alpha=rng.uniform(0.3, 1.0), beta=rng.uniform(-40, 20))
    elif k < 0.85:
        c1, c2 = np.array([rng.randint(0, 255) for _ in range(3)]), np.array([rng.randint(0, 255) for _ in range(3)])
        g = np.linspace(0, 1, H)[:, None, None] if rng.random() < 0.5 else np.linspace(0, 1, W)[None, :, None]
        bg = (c1 * (1 - g) + c2 * g)
        bg = np.broadcast_to(bg, (H, W, 3)).astype(np.uint8).copy()
    else:
        bg = np.full((H, W, 3), [rng.randint(0, 255)] * 3, np.uint8)
    n = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2, 12), bg.shape)
    return np.clip(bg + n, 0, 255).astype(np.uint8)


def random_H(rng, sw, sh, W, H, scale, tilt, rotmode):
    s = scale * min(W, H) * rng.uniform(0.9, 1.1) / max(sw, sh)
    cx, cy = rng.uniform(0.25, 0.75) * W, rng.uniform(0.25, 0.75) * H
    if rotmode == "up":
        ang = rng.gauss(0, 12)
    else:
        ang = rng.choice([0, 90, 180, 270]) + rng.gauss(0, 8) if rng.random() < 0.3 else rng.uniform(-180, 180)
    a = math.radians(ang)
    pts = np.float32([[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]]) * s
    rot = np.float32([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    pts = pts @ rot.T
    pts += np.float32([cx, cy])
    pts += np.float32([[rng.uniform(-1, 1) * tilt * np.ptp(pts[:, 0]), rng.uniform(-1, 1) * tilt * np.ptp(pts[:, 1])] for _ in range(4)])
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    return cv2.getPerspectiveTransform(src, pts.astype(np.float32)), pts


def convex(p):
    s = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(x > 0 for x in s) or all(x < 0 for x in s)


def make_scene(seed):
    rng = random.Random(seed)
    W = rng.choice([640, 640, 640, 480, 560])
    H = rng.choice([640, 640, 480, 560, 400])
    if rng.random() < 0.3:
        W, H = H, W
    bg = background(rng, W, H).astype(np.float32)
    canvas_mask = np.zeros((H, W), np.uint8)
    labels = []
    kind = rng.choices(["single", "slab", "toploader", "binder", "scatter", "slabs"], [0.2, 0.2, 0.08, 0.22, 0.15, 0.15])[0]
    maker = {"single": sleeve_obj, "slab": slab_obj, "toploader": toploader_obj, "binder": binder_obj}
    if kind in maker:
        plan = [(maker[kind], 0.85 if kind != "binder" else 0.9)]
    elif kind == "scatter":
        plan = [(rng.choice([sleeve_obj, sleeve_obj, toploader_obj]), 0.42) for _ in range(rng.randint(2, 6))]
    else:
        plan = [(slab_obj, 0.6) for _ in range(rng.randint(2, 3))]
    if rng.random() < 0.15:
        plan.append((back_obj, 0.4))
    shadow = np.zeros((H, W), np.float32)
    for make, scale in plan:
        for _try in range(25):
            obj, quads = make(rng)
            sh, sw = obj.shape[:2]
            tilt = rng.choice([0.0, 0.03, 0.06, 0.12])
            sc = scale if kind != "scatter" else scale * rng.uniform(0.5, 1)
            if make is binder_obj:
                sc = min(sc, 0.95)
            sc = sc * rng.uniform(0.6, 1.2) * (0.9 ** (_try // 4)) * (0.8 if kind == "slabs" else 1)
            Hm, pts = random_H(rng, sw, sh, W, H, sc, tilt, "up" if (kind == "binder" or rng.random() < 0.6) else "any")
            if not convex(pts) or pts.min() < -0.02 * min(W, H) or pts[:, 0].max() > W * 1.02 or pts[:, 1].max() > H * 1.02:
                continue
            warped = cv2.warpPerspective(obj, Hm, (W, H), flags=cv2.INTER_AREA if Hm[0, 0] < 1 else cv2.INTER_LINEAR)
            m = (warped[:, :, 3] > 20).astype(np.uint8)
            if (m & canvas_mask).sum() > 0.01 * m.sum():
                continue
            canvas_mask |= m
            a = warped[:, :, 3:4].astype(np.float32) / 255
            sd = cv2.GaussianBlur(np.roll(warped[:, :, 3], (rng.randint(4, 14), rng.randint(-8, 8)), (0, 1)).astype(np.float32) / 255, (0, 0), rng.uniform(4, 12))
            shadow = np.maximum(shadow, sd * rng.uniform(0.2, 0.6))
            bg = bg * (1 - shadow[:, :, None] * (1 - m[:, :, None]))
            bg = bg * (1 - a) + warped[:, :, :3].astype(np.float32) * a
            for q in quads:
                qd = cv2.perspectiveTransform(q[None], Hm)[0]
                labels.append(qd)
            break
    img = bg.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        for _ in range(rng.randint(1, 2)):
            col = (rng.randint(110, 180), rng.randint(130, 190), rng.randint(190, 235))
            cv2.ellipse(img, (rng.randint(0, W), rng.randint(0, H)), (rng.randint(20, 60), rng.randint(40, 120)), rng.randint(0, 180), 0, 360, col, -1)
    cast = np.array([rng.uniform(0.85, 1.15) for _ in range(3)])
    img = np.clip(img * cast, 0, 255)
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.6, 1.3), beta=rng.uniform(-40, 40))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if rng.random() < 0.5:
        vig = 1 - rng.uniform(0, 0.5) * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
        img = (img * vig[:, :, None]).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.2))
    if rng.random() < 0.15:
        k = np.zeros((9, 9)); k[4, :] = 1; k /= 9
        img = cv2.filter2D(img, -1, k)
    if rng.random() < 0.4:
        f = rng.uniform(0.35, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (W, H))
    img = np.clip(img + np.random.default_rng(seed).normal(0, rng.uniform(0, 8), img.shape), 0, 255).astype(np.uint8)
    return img, labels, (W, H), rng.randint(35, 95)


def write(args):
    seed, split, out = args
    img, labels, (W, H), q = make_scene(seed)
    name = f"{seed:06d}"
    cv2.imwrite(f"{out}/images/{split}/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    lines = []
    for p in labels:
        if p[:, 0].min() < 0 or p[:, 1].min() < 0 or p[:, 0].max() > W or p[:, 1].max() > H:
            p = np.clip(p, [0, 0], [W, H])
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        if (x1 - x0) < 12 or (y1 - y0) < 12:
            continue
        kp = " ".join(f"{x / W:.5f} {y / H:.5f} 2" for x, y in p)
        lines.append(f"0 {(x0 + x1) / 2 / W:.5f} {(y0 + y1) / 2 / H:.5f} {(x1 - x0) / W:.5f} {(y1 - y0) / H:.5f} {kp}")
    open(f"{out}/labels/{split}/{name}.txt", "w").write("\n".join(lines))
    return len(lines)


if __name__ == "__main__":
    out, ntrain, nval = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for s in ["train", "val"]:
        os.makedirs(f"{out}/images/{s}", exist_ok=True)
        os.makedirs(f"{out}/labels/{s}", exist_ok=True)
    jobs = [(i, "train", out) for i in range(ntrain)] + [(10_000_000 + i, "val", out) for i in range(nval)]
    with Pool(8) as p:
        n = sum(p.imap_unordered(write, jobs, chunksize=20))
    open(f"{out}/data.yaml", "w").write(f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: card\n")
    print("scenes", len(jobs), "cards", n)
