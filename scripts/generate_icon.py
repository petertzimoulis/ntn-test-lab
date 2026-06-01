from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
OUTPUT_PATH = ASSETS_DIR / "neutrino_icon.png"
ICO_OUTPUT_PATH = ASSETS_DIR / "neutrino.ico"
ICNS_OUTPUT_PATH = ASSETS_DIR / "neutrino.icns"


def rounded_panel(draw: ImageDraw.ImageDraw, size: int) -> None:
    margin = 56
    draw.rounded_rectangle(
        (margin, margin, size - margin, size - margin),
        radius=210,
        fill="#edf1f4",
        outline="#c2cad3",
        width=8,
    )


def draw_orbit(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color: str, width: int) -> None:
    draw.ellipse(box, outline=color, width=width)


def add_glow(base: Image.Image, center: tuple[int, int], radius: int, color: str) -> None:
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    x, y = center
    glow_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=32))
    base.alpha_composite(glow)


def generate_icon(size: int = 1024) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    rounded_panel(draw, size)
    add_glow(image, (size // 2, size // 2), 92, "#b7efe4")
    add_glow(image, (size // 2 + 134, size // 2 - 144), 38, "#b4d0ff")

    draw_orbit(draw, (184, 242, 840, 782), "#0f766e", 18)
    draw_orbit(draw, (276, 146, 744, 878), "#1d4ed8", 14)
    draw.arc((146, 308, 880, 720), start=212, end=354, fill="#f97316", width=24)

    draw.line((258, 736, 456, 548), fill="#f97316", width=28)
    draw.line((456, 548, 680, 382), fill="#f97316", width=18)
    draw.polygon([(680, 382), (640, 384), (666, 418)], fill="#f97316")

    draw.ellipse((440, 440, 584, 584), fill="#134e4a")
    draw.ellipse((468, 468, 556, 556), fill="#d8fffa")

    for x, y, radius, color in [
        (748, 510, 26, "#0f766e"),
        (610, 216, 22, "#1d4ed8"),
        (286, 616, 24, "#f97316"),
    ]:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    return image


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    icon = generate_icon()
    icon.save(OUTPUT_PATH)
    icon.save(ICO_OUTPUT_PATH, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    icon.save(ICNS_OUTPUT_PATH)
    print(OUTPUT_PATH)
    print(ICO_OUTPUT_PATH)
    print(ICNS_OUTPUT_PATH)


if __name__ == "__main__":
    main()
