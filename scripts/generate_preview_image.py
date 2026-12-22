"""
Generate the Watchman social preview image (1200×630 px OG image).
Outputs: src/serving/static/watchman-preview.png
         src/dashboard/static/watchman-preview.png  (copy for Streamlit static)

Run once:
    python scripts/generate_preview_image.py

Requires: Pillow  (already a transitive dependency via streamlit)
"""
from __future__ import annotations

import pathlib
import sys

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Pillow not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
    from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 630

# ── Brand colours (#12 WCAG AA palette) ──────────────────────────────────────
BG_DARK    = (15,  23,  42)   # slate-900  #0F172A
BG_CARD    = (30,  41,  59)   # slate-800  #1E293B
BLUE       = (37, 99, 235)    # blue-600   #2563EB
BLUE_LIGHT = (96, 165, 250)   # blue-400   #60A5FA
TEXT_WHITE = (248, 250, 252)  # slate-50   #F8FAFC
TEXT_MUTED = (148, 163, 184)  # slate-400  #94A3B8
AMBER      = (217, 119,  6)   # amber-600  #D97706
GREEN      = ( 22, 163, 74)   # green-600  #16A34A

img  = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
draw = ImageDraw.Draw(img)

# ── Background gradient bars ──────────────────────────────────────────────────
for i in range(HEIGHT):
    alpha = i / HEIGHT
    r = int(BG_DARK[0] + (BG_CARD[0] - BG_DARK[0]) * alpha * 0.4)
    g = int(BG_DARK[1] + (BG_CARD[1] - BG_DARK[1]) * alpha * 0.4)
    b = int(BG_DARK[2] + (BG_CARD[2] - BG_DARK[2]) * alpha * 0.4)
    draw.line([(0, i), (WIDTH, i)], fill=(r, g, b))

# ── Accent stripe top ─────────────────────────────────────────────────────────
draw.rectangle([0, 0, WIDTH, 6], fill=BLUE)

# ── Logo / icon area ──────────────────────────────────────────────────────────
draw.ellipse([72, 72, 172, 172], fill=BLUE)
# Eye icon (simplified)
draw.ellipse([92, 100, 152, 144], fill=TEXT_WHITE)
draw.ellipse([108, 108, 136, 136], fill=BLUE)
draw.ellipse([116, 116, 128, 128], fill=TEXT_WHITE)

# ── Load fonts (falls back to default if system fonts unavailable) ─────────────
def _font(size: int):
    for name in ["arial.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()

font_title    = _font(72)
font_subtitle = _font(32)
font_tag      = _font(24)
font_small    = _font(20)

# ── Title ─────────────────────────────────────────────────────────────────────
draw.text((200, 88), "Watchman", font=font_title, fill=TEXT_WHITE)
draw.text((200, 178), "Self-Healing ML Pipeline", font=font_subtitle, fill=BLUE_LIGHT)

# ── Divider ───────────────────────────────────────────────────────────────────
draw.rectangle([72, 240, WIDTH - 72, 243], fill=BG_CARD)

# ── Feature pills ─────────────────────────────────────────────────────────────
features = [
    ("🔍  Drift Detection",    BLUE),
    ("⚙️  Auto Retraining",    GREEN),
    ("🛡️  Validation Gate",    AMBER),
    ("🔄  Hot Model Swap",     BLUE_LIGHT),
]
x, y = 72, 272
for label, colour in features:
    bbox = draw.textbbox((0, 0), label, font=font_tag)
    w    = bbox[2] - bbox[0] + 32
    draw.rounded_rectangle([x, y, x + w, y + 42], radius=8, fill=BG_CARD, outline=colour, width=2)
    draw.text((x + 16, y + 9), label, font=font_tag, fill=colour)
    x += w + 16
    if x > WIDTH - 300:
        x  = 72
        y += 58

# ── Tagline ───────────────────────────────────────────────────────────────────
tagline = "Autonomous retraining · Immutable audit log · RBAC-secured dashboard"
draw.text((72, HEIGHT - 100), tagline, font=font_small, fill=TEXT_MUTED)

# ── URL badge ─────────────────────────────────────────────────────────────────
url_text = "watchman.local"
draw.text((WIDTH - 72 - 220, HEIGHT - 60), url_text, font=font_small, fill=BLUE_LIGHT)

# ── Save to both static directories ───────────────────────────────────────────
root = pathlib.Path(__file__).parent.parent

out_paths = [
    root / "src" / "serving"   / "static" / "watchman-preview.png",
    root / "src" / "dashboard" / "static" / "watchman-preview.png",
]

for out in out_paths:
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out), "PNG", optimize=True)
    print(f"✅ Saved: {out}")

print("\nSocial preview image generated (1200×630 px).")
print("Reference it in OG meta tags as: /static/watchman-preview.png")
