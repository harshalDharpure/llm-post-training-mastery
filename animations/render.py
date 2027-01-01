"""Render the gallery GIFs using Manim Community."""

from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FPS = 15
SCENES = {
    "SoftmaxTemperature": "softmax-temperature.gif",
    "TokenWeightedLoss": "token-weighted-loss.gif",
    "PPOClipping": "ppo-clipping.gif",
}


def encode_gif(sources: list[Path]) -> bytes:
    """Encode clean PNG frames with a shared palette and no dithering."""
    frames = []
    for source in sources:
        with Image.open(source) as image:
            frames.append(image.convert("RGB"))

    stride = max(1, len(frames) // 12)
    samples = frames[::stride]
    montage = Image.new("RGB", (240, 135 * len(samples)))
    for index, frame in enumerate(samples):
        montage.paste(frame.resize((240, 135)), (0, index * 135))

    palette = montage.quantize(colors=128)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    ticks = [round(index * 100 / FPS) for index in range(len(frames) + 1)]
    durations = [10 * (end - start) for start, end in zip(ticks, ticks[1:])]
    output = BytesIO()
    indexed[0].save(
        output, format="GIF", save_all=True, append_images=indexed[1:],
        duration=durations, loop=0, disposal=1, optimize=True,
    )
    return output.getvalue()


def frame_number(file: Path) -> int:
    suffix = re.search(r"(\d+)$", file.stem)
    if suffix is None:
        raise RuntimeError(f"Manim frame is missing its index: {file.name}")
    return int(suffix[1])


def main() -> None:
    with TemporaryDirectory(prefix="llm-manim-") as working_directory:
        subprocess.run(
            [
                sys.executable, "-B", "-m", "manim", "render",
                "--format", "png", "--fps", str(FPS), "--resolution", "960,540",
                "--disable_caching", "--progress_bar", "none",
                "--media_dir", working_directory,
                str(ROOT / "animations" / "llm_math.py"),
                *SCENES,
            ],
            cwd=ROOT,
            check=True,
        )
        rendered = {}
        for scene, filename in SCENES.items():
            frames = sorted(Path(working_directory).rglob(f"{scene}*.png"), key=frame_number)
            if len(frames) < 2:
                raise RuntimeError(f"Expected multiple rendered frames for {scene}")
            rendered[filename] = encode_gif(frames)

        gallery = ROOT / "assets" / "animations"
        gallery.mkdir(parents=True, exist_ok=True)
        for filename, gif in rendered.items():
            destination = gallery / filename
            destination.write_bytes(gif)
            print(f"Published {destination.relative_to(ROOT)} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
