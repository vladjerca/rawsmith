import numpy as np

from rawsmith.pipeline.creative import LOOKS_DIR, lab_of, rgb_of, write_cube


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def hue_band(hue, centre, width):
    """Soft weight for hues (degrees) within width of centre."""
    d = np.abs((hue - centre + 180) % 360 - 180)
    return np.clip(1 - d / width, 0, 1) ** 2


def s_curve(l, amount):
    x = l / 100
    return 100 * (x + amount * (x - 0.5) * (1 - np.abs(2 * x - 1)))


def split(lab):
    l, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    return l, a, b, np.degrees(np.arctan2(b, a)) % 360, np.hypot(a, b)


def join(l, chroma, hue):
    rad = np.radians(hue)
    return np.stack([l, chroma * np.cos(rad), chroma * np.sin(rad)], -1)


def teal_orange(rgb):
    l, a, b, hue, chroma = split(lab_of(rgb))
    shadows, highs = 1 - smoothstep(15, 55, l), smoothstep(45, 90, l)
    greens = hue_band(hue, 135, 60)
    skin = hue_band(hue, 55, 30)
    hue = hue + greens * ((200 - hue + 180) % 360 - 180) * 0.45
    chroma = chroma * (1 - 0.25 * greens) * (1 + 0.12 * skin)
    lab = join(s_curve(l, 0.18), chroma, hue)
    lab[:, 1] += -7 * shadows + 4 * highs
    lab[:, 2] += -9 * shadows + 9 * highs
    return rgb_of(lab)


def moody_matte(rgb):
    l, a, b, hue, chroma = split(lab_of(rgb))
    greens = hue_band(hue, 130, 60)
    skin = hue_band(hue, 55, 30)
    blues = hue_band(hue, 260, 50)
    l = s_curve(l, 0.25)
    l = 7 + l * 0.9
    hue = hue + greens * ((95 - hue + 180) % 360 - 180) * 0.35
    chroma = chroma * (0.85 - 0.35 * greens + 0.2 * skin + 0.05 * blues)
    lab = join(l, chroma, hue)
    shadows, highs = 1 - smoothstep(20, 60, l), smoothstep(50, 95, l)
    lab[:, 1] += -2 * shadows + 2 * highs
    lab[:, 2] += -5 * shadows + 6 * highs
    return rgb_of(lab)


def punchy_travel(rgb):
    l, a, b, hue, chroma = split(lab_of(rgb))
    blues = hue_band(hue, 255, 45)
    greens = hue_band(hue, 135, 50)
    vibrance = 1 + 0.35 * (1 - smoothstep(10, 45, chroma))
    chroma = chroma * vibrance * (1 + 0.25 * blues + 0.1 * greens)
    l = s_curve(l, 0.3) - 6 * blues * smoothstep(40, 80, l)
    lab = join(l, chroma, hue)
    lab[:, 2] += 3 * smoothstep(50, 95, l)
    return rgb_of(lab)


LOOKS = {"teal-orange": teal_orange, "moody-matte": moody_matte, "punchy-travel": punchy_travel}


def main():
    LOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in LOOKS.items():
        write_cube(LOOKS_DIR / f"{name}.cube", fn, title=name)
        print("wrote", LOOKS_DIR / f"{name}.cube")


if __name__ == "__main__":
    main()
