# Unlimited-SVG Studio

<p align="center">
  <b>A local WebUI workbench for <a href="https://github.com/baidu/Unlimited-SVG">baidu/Unlimited-SVG</a> — engineered for 12GB consumer GPUs (NVIDIA CUDA & Intel Arc XPU) with live stroke-by-stroke SVG preview and drawing playback.</b>
</p>

<p align="center">
  <a href="#english">English</a> •
  <a href="#中文说明">中文说明</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Backend-CUDA%20%7C%20Intel%20Arc%20XPU%20%7C%20CPU-76B900.svg" alt="Backend">
  <img src="https://img.shields.io/badge/VRAM-12GB%20Optimized-orange.svg" alt="12GB VRAM">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
</p>

<!-- TODO: Replace with a short GIF showing live stroke-by-stroke generation & playback -->
<!-- ![Unlimited-SVG Studio Demo](assets/demo.gif) -->

---

<a id="english"></a>
## English

### Highlights

* **12GB VRAM Friendly (~3.85 GB Resident)**:
  * **SDPA Patching**: Automatically patches remote model code to replace eager attention with `scaled_dot_product_attention`.
  * **INT8 Decoder Quantization (`torchao`)**: Quantizes decoder linear layers (`model.layers.*`) to INT8 while keeping the vision encoder (`sam_model` / `vision_model` / `projector`) in BF16 to preserve fine line fidelity.
  * **Smart 8-bit KV Cache (`optimum-quanto`)**: Automatically uses native BF16 KV cache on shorter SVGs for maximum speed, and switches to 8-bit KV cache on long contexts (>12K tokens) to prevent OOM.
  * **2048px Support on 12GB GPUs**: Uses patched Vision SDPA, with automatic `Vision=CPU-Offload` fallback when VRAM is tight.
* **Cross-Backend & Portable by Default**:
  * Auto-detects **NVIDIA CUDA**, **Intel Arc XPU** (native PyTorch XPU on Windows/Linux), or **CPU**.
  * **Portable Cache Mode (`USVG_PORTABLE_CACHE=1`)**: Keeps Hugging Face weights, PyTorch cache, and Gradio temp files inside the project folder so your system drive stays clean.
* **Watch It Draw — Live Preview & Step Playback**:
  * **Real-Time Stroke Preview**: Streams tokens via `TextIteratorStreamer`, auto-closes partial SVG tags with XML validation, and refreshes the canvas live without flickering.
  * **Step-by-Step Drawing Playback**: Scrub through or replay every single `<path>` / primitive from stroke `1` to `N` with `1x / 3x / 10x` speed control.
  * **Interactive Inspector**: Smooth wheel zoom (`0.2x–20x`), drag pan, white / checkerboard / dark background toggles, original-image opacity overlay, and zero-dependency browser `2x PNG` export.
* **Production-Ready Post-Processing**:
  * **Auto Aspect-Ratio Restoration**: Removes the `127`-gray padding added during preprocessing and recalculates `viewBox` to match the original image ratio.
  * **Loop Circuit Breaker & Rescue**: Detects repetitive stroke loops, stops generation automatically, trims repeated tails, and rescues valid SVG output.
  * **SVG Minification & Local History**: Rounds redundant decimals, prunes empty groups, and lets you reload past outputs directly in the UI.

### Quick Start

#### Windows (PowerShell)
```powershell
git clone https://github.com/Maolaohei/Unlimited-SVG-Studio.git
cd Unlimited-SVG-Studio

# Auto-detect GPU (or specify: -Backend cuda | xpu | cpu)
powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Backend auto

# Launch WebUI (opens http://127.0.0.1:7860)
.\start.bat
```

#### Linux / WSL
```bash
git clone https://github.com/Maolaohei/Unlimited-SVG-Studio.git
cd Unlimited-SVG-Studio

# Auto-detect GPU (or specify: --backend cuda | xpu | cpu)
bash scripts/install.sh --backend auto

# Launch WebUI
bash start.sh
```

> **Note**: First launch downloads `baidu/Unlimited-SVG` (~6.2 GB). If Hugging Face is slow in your region, uncomment `HF_ENDPOINT=https://hf-mirror.com` in `.env` (copy from `.env.example`).

### Verified Benchmark (Intel Arc B580 12GB, Windows 11)

Measured with `scripts/verify.py --benchmark` on a 512×384 test image, Intel Arc B580 12GB, Windows 11, PyTorch XPU.

| Resolution | Vision Path | Decoder Precision | KV Cache | Resident VRAM | Peak VRAM | Generation Time | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1024×1024 (KV=BF16)** | XPU | INT8 (`torchao`) + SDPA | BF16 | 3.85 GB | 4.31 GB | 14.7s | Baseline for short SVGs |
| **1024×1024 (KV=INT8)** | XPU | INT8 (`torchao`) + SDPA | INT8 | 3.85 GB | 4.31 GB | 19.8s | Lower memory on long contexts |
| **2048×2048** | CPU-Offload | INT8 (`torchao`) + SDPA | Auto | 3.85 GB | 4.25 GB | 34.6s | Auto-verified by `scripts/verify.py` |

`KV=BF16` vs `KV=INT8` on the same 1024×1024 run: see the two rows above. The INT8 cache is selected automatically only for very long contexts; short SVGs stay on BF16 for speed.

### Configuration (`.env`)

Copy `.env.example` to `.env` to customize behavior without touching code:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USVG_PORTABLE_CACHE` | `1` | Keep HF/Torch/Gradio caches inside project directory |
| `USVG_DATA_DIR` | Project root | Base folder for `cache/`, `tmp/`, and `outputs/` |
| `USVG_MODEL_ID` | `baidu/Unlimited-SVG` | Hugging Face repo ID or local model directory path |
| `USVG_DEVICE` | `auto` | Force backend: `auto`, `cuda`, `xpu`, or `cpu` |
| `USVG_SKIP_REMOTE_PATCH` | `0` | Set `1` to never write patched remote model files |
| `USVG_HOST` / `USVG_PORT` | `127.0.0.1` / `7860` | WebUI bind address and port |
| `HF_ENDPOINT` | *(unset)* | Optional mirror URL (e.g. `https://hf-mirror.com`) |

---

<a id="中文说明"></a>
## 中文说明

**Unlimited-SVG Studio** 是面向 [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) 的本地可视化工作台。针对原仓库偏重 Linux + 大显存 NVIDIA vLLM 的部署门槛，本项目做了 **12GB 消费级显卡深度优化**、**NVIDIA CUDA / Intel Arc XPU 双后端兼容**，并加入了**实时逐笔绘制预览与步骤回放**体验。

### 核心特性

* **12GB 显存友好（常驻低至 ~3.85 GB）**
  * **SDPA 加速**：自动为远程模型代码修补 `scaled_dot_product_attention`，大幅降低长上下文与大图注意力峰值显存。
  * **解码器 INT8 量化（`torchao`）**：仅量化语言解码器线性层（`model.layers.*`），视觉编码器与 `projector` 保持 BF16 精度，兼顾省显存与细线还原度。
  * **智能 8-bit KV Cache（`optimum-quanto`）**：短图默认用原生 BF16 换取更高速度，超长 SVG（>12K tokens）自动启用 8-bit KV Cache 防爆显存。
  * **12GB 卡支持 2048px**：视觉编码器 SDPA 修补 + 显存不足时自动启用 `Vision=CPU-Offload` 兜底。
* **跨显卡自动适配 + 便携不占 C 盘**
  * 自动识别 **NVIDIA CUDA**、**Intel Arc XPU**（原生 PyTorch XPU）或 **CPU**。
  * 默认开启便携缓存模式（`USVG_PORTABLE_CACHE=1`），模型权重、依赖缓存与 Gradio 临时文件全部落在项目目录内，不污染系统盘。
* **看得见的绘制过程：实时预览 + 逐步回放**
  * **生成中实时逐笔预览**：流式解析已生成的 SVG 图元，自动补齐闭合标签并校验 XML 合法性，无闪屏实时刷新画布，肉眼可见矢量图一笔一笔长出来。
  * **完成后绘制回放器**：支持时间轴拖动与 `1x / 3x / 10x` 倍速播放，完整复盘从第 1 笔到最后一笔的绘制顺序。
  * **专业级交互检查**：滚轮无损缩放（`0.2x–20x`）、拖拽平移、白底/透明棋盘格/深灰底切换、原图透明度叠加对比、前端原生 Canvas 一键导出 `2×` 高清 PNG。
* **实用后处理与容错**
  * **自动去灰边、还原原图比例**：自动裁切预处理引入的 `127` 灰底填充并重算 `viewBox`，导出即贴合原图长宽比。
  * **死循环熔断与残缺抢救**：检测到重复 `<path>` 循环时自动刹停、清理重复尾部并补齐标签；手动点击「停止生成」同样可抢救已生成画面。
  * **SVG 体积瘦身 & 本地历史画廊**：自动精简浮点精度与空组，支持在页面内直接回看历史生成作品。

### 快速开始

#### Windows（PowerShell）
```powershell
git clone https://github.com/Maolaohei/Unlimited-SVG-Studio.git
cd Unlimited-SVG-Studio

# 自动检测显卡安装对应 PyTorch（也可手动指定 -Backend cuda / xpu / cpu）
powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Backend auto

# 双击或命令行启动（默认打开 http://127.0.0.1:7860）
.\start.bat
```

#### Linux / WSL
```bash
git clone https://github.com/Maolaohei/Unlimited-SVG-Studio.git
cd Unlimited-SVG-Studio

# 自动检测显卡（也可指定 --backend cuda / xpu / cpu）
bash scripts/install.sh --backend auto

# 启动服务
bash start.sh
```

> **提示**：首次运行会自动下载 `baidu/Unlimited-SVG`（约 6.2 GB）。国内网络可复制 `.env.example` 为 `.env` 并取消注释 `HF_ENDPOINT=https://hf-mirror.com`，或从 ModelScope 下载后将 `USVG_MODEL_ID` 指向本地模型目录。

### 自检工具
```bash
python scripts/verify.py
```

---

## Acknowledgements & Citation

This project is an independent community WebUI built on top of [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (MIT License). All model weights and core capabilities belong to the original authors.

```bibtex
@misc{unlimitedsvg2026,
  title  = {Unlimited SVG Works: Trace On -- Projection of Visual Worlds into SVG-Anything},
  author = {Baidu ERNIE, Multimodal Team},
  year   = {2026},
  url    = {https://unlimited-svg.github.io/}
}
```

## License

This repository is released under the [MIT License](LICENSE).
