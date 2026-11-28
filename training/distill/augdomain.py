"""Photometric augmentations of classified-ad photos, applied after the geometric ones, plus tight boxes from the corners."""
import random
import cv2
import numpy as np


class Domain:
    """Glare, specular spots, motion and defocus blur, low light, colour cast, sensor noise, JPEG artefacts (photometric only);
    then each box is reset to the bounds of its 4 corners, since a rotated box's corners give a loose one."""

    def __init__(self, p=0.8):
        self.p = p

    def __call__(self, labels):
        img = labels["img"]
        if random.random() < self.p:
            img = photometric(img)
        labels["img"] = img
        inst = labels.get("instances")
        if inst is not None and len(inst) and inst.keypoints is not None:
            h, w = img.shape[:2]
            inst.convert_bbox("xyxy")
            if inst.normalized:
                inst.denormalize(w, h)
            k = inst.keypoints[..., :2]
            box = np.concatenate([k.min(1), k.max(1)], 1)
            box[:, [0, 2]] = box[:, [0, 2]].clip(0, w)
            box[:, [1, 3]] = box[:, [1, 3]].clip(0, h)
            inst.update(box.astype(np.float32))
        return labels


def photometric(img):
    img = img.copy()
    h, w = img.shape[:2]
    if random.random() < 0.35:  # glare band
        a = random.uniform(0, np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx * np.cos(a) + yy * np.sin(a)) / max(h, w)
        band = np.exp(-((t - random.uniform(0, 1)) ** 2) / (2 * random.uniform(0.02, 0.2) ** 2)) * random.uniform(0.2, 0.7)
        img = (img * (1 - band[..., None]) + 255 * band[..., None]).clip(0, 255).astype(np.uint8)
    if random.random() < 0.3:  # specular spots
        for _ in range(random.randint(1, 3)):
            m = np.zeros((h, w), np.float32)
            cv2.ellipse(m, (random.randint(0, w), random.randint(0, h)), (random.randint(10, w // 6), random.randint(5, h // 10)),
                        random.uniform(0, 180), 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), random.uniform(5, 25)) * random.uniform(0.4, 0.9)
            img = (img * (1 - m[..., None]) + 255 * m[..., None]).clip(0, 255).astype(np.uint8)
    if random.random() < 0.2:  # motion blur
        k = random.choice([5, 7, 9, 13])
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    elif random.random() < 0.2:  # defocus
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.8, 2.5))
    if random.random() < 0.25:  # low light
        g = random.uniform(1.3, 2.2)
        img = (255 * (img / 255.0) ** g * random.uniform(0.6, 1.0)).clip(0, 255).astype(np.uint8)
    if random.random() < 0.2:  # warm/cool cast
        img = (img * np.array([random.uniform(0.8, 1.15) for _ in range(3)])).clip(0, 255).astype(np.uint8)
    if random.random() < 0.3:  # sensor noise
        img = (img + np.random.normal(0, random.uniform(2, 10), img.shape)).clip(0, 255).astype(np.uint8)
    if random.random() < 0.4:  # jpeg
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(25, 85)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img
