"""Image-to-Film: AI super-resolution + film simulation pipeline.

A Gradio web app that enhances low-resolution photos using Real-ESRGAN
and applies classic film stock LUT simulations.
"""

import tempfile
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from download_luts import download_luts
from utils.film_simulation import apply_lut, apply_lut_from_file, list_available_luts
from utils.super_resolution import upscale

# ---------------------------------------------------------------------------
# Startup: download LUTs if needed
# ---------------------------------------------------------------------------
print("Checking LUT files...")
download_luts()
print("LUT files ready.")

# ---------------------------------------------------------------------------
# Processing functions
# ---------------------------------------------------------------------------


def get_lut_choices() -> list[str]:
    """Get available LUT names for dropdown."""
    luts = list_available_luts()
    return luts if luts else ["No LUTs available"]


def process_single(
    image: Image.Image | None,
    enable_upscale: bool,
    scale: int,
    enable_lut: bool,
    lut_name: str,
    lut_intensity: float,
    custom_lut_file: str | None,
) -> Image.Image | None:
    """Process a single image through the pipeline."""
    if image is None:
        return None

    try:
        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Step 1: Super-resolution
        if enable_upscale:
            gr.Info(f"Upscaling {image.size[0]}x{image.size[1]} by {scale}x...")
            image = upscale(image, scale=scale)
            gr.Info(f"Upscaled to {image.size[0]}x{image.size[1]}")

        # Step 2: Film simulation via LUT
        if enable_lut:
            if custom_lut_file:
                gr.Info("Applying custom LUT...")
                image = apply_lut_from_file(image, custom_lut_file, intensity=lut_intensity)
            elif lut_name and lut_name != "No LUTs available":
                gr.Info(f"Applying film simulation: {lut_name}...")
                image = apply_lut(image, lut_name, intensity=lut_intensity)

        return image
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        print(f"Processing error:\n{traceback.format_exc()}")
        raise gr.Error(f"处理失败: {error_msg}")


def process_batch(
    images: list[str] | None,
    enable_upscale: bool,
    scale: int,
    enable_lut: bool,
    lut_name: str,
    lut_intensity: float,
    custom_lut_file: str | None,
) -> list[str]:
    """Process multiple images through the pipeline."""
    if not images:
        return []

    output_dir = tempfile.mkdtemp()
    results = []

    for i, img_path in enumerate(images):
        gr.Info(f"Processing image {i + 1}/{len(images)}...")
        image = Image.open(img_path).convert("RGB")

        processed = process_single(
            image, enable_upscale, scale, enable_lut, lut_name, lut_intensity, custom_lut_file
        )

        if processed is not None:
            out_path = Path(output_dir) / f"processed_{i + 1:03d}.png"
            processed.save(str(out_path), "PNG")
            results.append(str(out_path))

    return results


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

DESCRIPTION = """
# 🎞️ Image-to-Film

**AI 超分辨率 + 经典胶片模拟**

将低分辨率、色彩平淡的照片转化为高画质胶片风格影像。

**管线流程：** 输入照片 → Real-ESRGAN AI 超分 → 3D LUT 胶片模拟 → 输出

---
"""

with gr.Blocks(
    title="Image-to-Film",
    theme=gr.themes.Soft(),
    css="""
    .contain { max-width: 1200px; margin: auto; }
    footer { display: none !important; }
    """,
) as demo:

    gr.Markdown(DESCRIPTION)

    with gr.Tabs():
        # ---- Single Image Tab ----
        with gr.TabItem("单张处理", id="single"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(
                        label="输入图片",
                        type="pil",
                        height=400,
                    )

                    gr.Markdown("### ⚙️ 处理选项")

                    with gr.Group():
                        gr.Markdown("**AI 超分辨率**")
                        enable_upscale = gr.Checkbox(
                            label="启用 Real-ESRGAN 超分",
                            value=True,
                        )
                        scale_radio = gr.Radio(
                            choices=[2, 4],
                            value=4,
                            label="放大倍数",
                        )

                    with gr.Group():
                        gr.Markdown("**胶片模拟**")
                        enable_lut = gr.Checkbox(
                            label="启用胶片模拟 (LUT)",
                            value=True,
                        )
                        lut_dropdown = gr.Dropdown(
                            choices=get_lut_choices(),
                            label="选择胶片预设",
                            value=get_lut_choices()[0] if get_lut_choices() else None,
                            filterable=True,
                        )
                        lut_intensity = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=1.0,
                            step=0.05,
                            label="LUT 强度",
                        )
                        custom_lut = gr.File(
                            label="或上传自定义 .cube LUT 文件（可选）",
                            file_types=[".cube"],
                            type="filepath",
                        )

                    process_btn = gr.Button(
                        "🚀 开始处理",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    output_image = gr.Image(
                        label="输出结果",
                        type="pil",
                        height=400,
                    )

            process_btn.click(
                fn=process_single,
                inputs=[
                    input_image,
                    enable_upscale,
                    scale_radio,
                    enable_lut,
                    lut_dropdown,
                    lut_intensity,
                    custom_lut,
                ],
                outputs=output_image,
                api_name=False,
            )

        # ---- Batch Processing Tab ----
        with gr.TabItem("批量处理", id="batch"):
            with gr.Row():
                with gr.Column(scale=1):
                    batch_input = gr.File(
                        label="上传多张图片",
                        file_count="multiple",
                        file_types=["image"],
                        type="filepath",
                    )

                    with gr.Group():
                        gr.Markdown("**AI 超分辨率**")
                        batch_enable_upscale = gr.Checkbox(
                            label="启用 Real-ESRGAN 超分",
                            value=True,
                        )
                        batch_scale = gr.Radio(
                            choices=[2, 4],
                            value=4,
                            label="放大倍数",
                        )

                    with gr.Group():
                        gr.Markdown("**胶片模拟**")
                        batch_enable_lut = gr.Checkbox(
                            label="启用胶片模拟 (LUT)",
                            value=True,
                        )
                        batch_lut_dropdown = gr.Dropdown(
                            choices=get_lut_choices(),
                            label="选择胶片预设",
                            value=get_lut_choices()[0] if get_lut_choices() else None,
                            filterable=True,
                        )
                        batch_lut_intensity = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=1.0,
                            step=0.05,
                            label="LUT 强度",
                        )
                        batch_custom_lut = gr.File(
                            label="或上传自定义 .cube LUT 文件（可选）",
                            file_types=[".cube"],
                            type="filepath",
                        )

                    batch_btn = gr.Button(
                        "🚀 批量处理",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column(scale=1):
                    batch_output = gr.Gallery(
                        label="处理结果",
                        columns=2,
                        height=500,
                    )

            batch_btn.click(
                fn=process_batch,
                inputs=[
                    batch_input,
                    batch_enable_upscale,
                    batch_scale,
                    batch_enable_lut,
                    batch_lut_dropdown,
                    batch_lut_intensity,
                    batch_custom_lut,
                ],
                outputs=batch_output,
                api_name=False,
            )

    gr.Markdown(
        """
        ---
        **LUT 来源**: [G'MIC Film Emulation](https://gmic.eu/color_presets/) via
        [YahiaAngelo/Film-Luts](https://github.com/YahiaAngelo/Film-Luts) (MIT License)
        | **超分模型**: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
        """
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)
