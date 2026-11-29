
"""Create an interactive Plotly HTML animation from saved UMAP PNGs."""

import argparse
import base64
import re
from pathlib import Path

import plotly.graph_objects as go
from PIL import Image


def png_to_uri(path: Path) -> str:
    """Encode a PNG image as a base64 data URI."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def get_epoch(path: Path) -> int:
    """Extract the epoch number from a simclr_epoch_XXXX directory."""
    match = re.search(r"simclr_epoch_(\d+)", path.parent.name)
    if match is None:
        raise ValueError(f"Invalid epoch directory: {path.parent}")
    return int(match.group(1))


def create_animation(
    input_dir: str,
    image_pattern: str = "umap_train_test.png",
    output_html: str = "umap_animation.html",
    frame_duration: int = 500,
) -> None:
    """Create an interactive animation from consecutive UMAP PNG files.

    Args:
        input_dir: Directory containing simclr_epoch_XXXX subdirectories.
        image_pattern: PNG filename or glob pattern, e.g. 'umap*.png'.
        output_html: Destination path for the standalone HTML animation.
        frame_duration: Time per animation frame in milliseconds.
    """
    root = Path(input_dir).expanduser()

    paths = sorted(
        root.glob(f"simclr_epoch_*/{image_pattern}"),
        key=get_epoch,
    )

    if not paths:
        raise FileNotFoundError(
            f"No images matching '{image_pattern}' found in {root}"
        )

    epochs = [get_epoch(path) for path in paths]

    with Image.open(paths[0]) as img:
        width, height = img.size

    frames = [
        go.Frame(
            data=[go.Image(source=png_to_uri(path))],
            name=str(epoch),
        )
        for path, epoch in zip(paths, epochs)
    ]

    fig = go.Figure(
        data=[go.Image(source=png_to_uri(paths[0]))],
        frames=frames,
    )

    fig.update_layout(
        title=f"UMAP Evolution — Epoch {epochs[0]}",
        width=min(width, 1200),
        height=int(height * min(width, 1200) / width) + 100,
        margin=dict(l=10, r=10, t=50, b=100),
        xaxis=dict(visible=False, range=[0, width]),
        yaxis=dict(
            visible=False,
            range=[height, 0],
            scaleanchor="x",
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0,
                y=0,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(
                                    duration=frame_duration,
                                    redraw=True,
                                ),
                                transition=dict(duration=0),
                                fromcurrent=True,
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=True),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.2,
                len=0.78,
                currentvalue=dict(prefix="Epoch: "),
                steps=[
                    dict(
                        label=str(epoch),
                        method="animate",
                        args=[
                            [str(epoch)],
                            dict(
                                mode="immediate",
                                frame=dict(duration=0, redraw=True),
                                transition=dict(duration=0),
                            ),
                        ],
                    )
                    for epoch in epochs
                ],
            )
        ],
    )

    fig.write_html(output_html, include_plotlyjs=True)
    print(f"Saved {len(paths)} frames to {output_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Animate training UMAP PNGs using Plotly."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument(
        "--image-pattern", default="umap_train_test.png"
    )
    parser.add_argument(
        "--output-html", default="umap_animation.html"
    )
    parser.add_argument("--frame-duration", type=int, default=500)

    args = parser.parse_args()

    create_animation(
        input_dir=args.input_dir,
        image_pattern=args.image_pattern,
        output_html=args.output_html,
        frame_duration=args.frame_duration,
    )
