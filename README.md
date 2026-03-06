---
title: Image-to-Film
emoji: 🎞️
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: "4.44.0"
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
---

# 🎞️ Image-to-Film

AI 超分辨率 + 经典胶片模拟管线。将低分辨率、色彩平淡的照片转化为高画质胶片风格影像。

## 功能

- **AI 超分辨率**: Real-ESRGAN 2x/4x 超分，提升画质细节
- **胶片模拟**: 30+ 经典胶片 3D LUT 预设（Kodak Portra、Fuji Pro 400H、Kodak Tri-X 等）
- **自定义 LUT**: 支持上传 .cube 格式 LUT 文件
- **批量处理**: 支持多张照片批量处理
- **强度调节**: LUT 效果强度可调（0-100%）

## 技术栈

| 组件 | 技术 |
|------|------|
| AI 超分 | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| 胶片模拟 | [colour-science](https://www.colour-science.org/) + 3D LUT |
| LUT 资源 | [G'MIC Film Emulation](https://gmic.eu/color_presets/) |
| Web 框架 | [Gradio](https://gradio.app/) |
| 部署 | [HuggingFace Spaces](https://huggingface.co/spaces) (免费 GPU) |

## 本地运行

```bash
pip install -r requirements.txt
python download_luts.py   # 下载胶片 LUT 预设
python app.py
```

## 部署到 HuggingFace Spaces

1. 在 HuggingFace 创建新的 Space（选择 Gradio SDK）
2. 将本仓库推送到 Space 仓库
3. LUT 文件会在首次启动时自动下载

## LUT 来源

胶片模拟 LUT 来自 [G'MIC Film Emulation](https://gmic.eu/color_presets/)，
通过 [YahiaAngelo/Film-Luts](https://github.com/YahiaAngelo/Film-Luts)（MIT License）提供。

## License

MIT
