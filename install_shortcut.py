"""
Створює іконку thanos.ico і ярлики «Thanos» на робочому столі та в меню Пуск.

    .venv\\Scripts\\python.exe install_shortcut.py

Ярлик запускає Thanos без вікна консолі (pythonw). Повторний клік по ярлику
перезапускає програму начисто (попередня копія зупиняється сама).
"""
import math
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ICON = os.path.join(HERE, "thanos.ico")
PYTHONW = os.path.join(HERE, ".venv", "Scripts", "pythonw.exe")
SCRIPT = os.path.join(HERE, "thanos.py")


def make_icon(path):
    n = 256
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # gold gauntlet disc
    d.ellipse((6, 6, n - 6, n - 6), fill=(150, 105, 25, 255))
    d.ellipse((18, 18, n - 18, n - 18), fill=(215, 165, 50, 255))
    d.ellipse((34, 34, n - 34, n - 34), fill=(70, 30, 95, 255))  # Thanos purple
    # six infinity stones in a ring
    stones = [(40, 120, 255), (230, 40, 40), (160, 60, 230), (250, 220, 40), (255, 140, 20), (40, 200, 90)]
    glow = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    c, r, sr = n / 2, 58, 22
    for i, col in enumerate(stones):
        a = -math.pi / 2 + i * 2 * math.pi / 6
        x, y = c + r * math.cos(a), c + r * math.sin(a)
        g.ellipse((x - sr - 8, y - sr - 8, x + sr + 8, y + sr + 8), fill=col + (150,))
    glow = glow.filter(ImageFilter.GaussianBlur(7))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    for i, col in enumerate(stones):
        a = -math.pi / 2 + i * 2 * math.pi / 6
        x, y = c + r * math.cos(a), c + r * math.sin(a)
        d.ellipse((x - sr, y - sr, x + sr, y + sr), fill=col + (255,), outline=(255, 235, 170, 255), width=3)
        d.ellipse((x - sr * 0.45, y - sr * 0.6, x - sr * 0.05, y - sr * 0.2), fill=(255, 255, 255, 170))  # shine
    img.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def ps_quote(s):
    return "'" + s.replace("'", "''") + "'"


def make_shortcuts():
    ps = f"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Thanos.lnk'),
    (Join-Path ([Environment]::GetFolderPath('Programs')) 'Thanos.lnk')
)
foreach ($t in $targets) {{
    $lnk = $shell.CreateShortcut($t)
    $lnk.TargetPath = {ps_quote(PYTHONW)}
    $lnk.Arguments = {ps_quote('"' + SCRIPT + '"')}
    $lnk.WorkingDirectory = {ps_quote(HERE)}
    $lnk.IconLocation = {ps_quote(ICON + ",0")}
    $lnk.Description = 'Thanos: snap your fingers, vanish from the camera'
    $lnk.Save()
    Write-Output $t
}}
"""
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(out.stderr)
    return [line for line in out.stdout.splitlines() if line.strip()]


if __name__ == "__main__":
    if not os.path.exists(PYTHONW):
        sys.exit("Run run.bat once first, it creates .venv")
    make_icon(ICON)
    print("Icon:", ICON)
    for p in make_shortcuts():
        print("Shortcut:", p)
