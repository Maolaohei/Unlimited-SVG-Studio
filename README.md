# Unlimited-SVG Studio

位图 → 矢量 SVG 工作台，双引擎：

| 引擎 | 后端 | 特点 |
| --- | --- | --- |
| vtracer | 纯 CPU 描摹 | 秒级出图，4 预设（photo / art / flat / detail） |
| llama.cpp | GGUF + Vulkan（Intel Arc / NVIDIA / CPU） | Q8_0 主模型 + F16 mmproj，DRY 防循环，可选 ngram-map-k4v 推测解码 |

## 快速开始

```powershell
# Windows
powershell -File scripts/install.ps1
copy .env.example .env                          # 按需修改模型路径
powershell -File start.ps1                      # 启动工作台 http://127.0.0.1:7860
```

```bash
# Linux / macOS
bash scripts/install.sh
bash start.sh
```

## 模型获取

见 [tools/gguf/model_setup.md](tools/gguf/model_setup.md)：
- 下载 GGUF（Unlimited-SVG-Q8_0.gguf + mmproj-Unlimited-SVG-F16.gguf），或用 convert_hf_to_gguf.py 自转并做功能校验（prompt_tokens ≈ 1200 @ 2048²）。
- llama-server 二进制：Vulkan / CUDA / CPU 任选，Vulkan 在 Intel Arc 上实测最快。

## 目录

```
app.py                  # Gradio 工作台
engines/                # 双引擎 + 统一流式接口（GenConfig / StreamEvent）
svg_live.py             # 实时预览 / 渐进渲染 / 熔断 / 后处理
preprocess.py           # 官方风格预处理（透明合成白、LANCZOS、127 灰 pad）
scripts/verify.py       # 部署自检（隐私扫描 / 引擎导入 / SVG 解析）
tools/gguf/             # GGUF 下载、自转、llama-server 启动脚本
```

## 基准（Intel Arc B580 12GB · llama.cpp b12774 Vulkan · 2048² 输入 · max 16384 tok）

| 组 | 采样 | 停止 | 耗时 | 速度 | 输出 | 布局还原 (sim / x / y) |
| --- | --- | --- | --- | --- | --- | --- |
| G1 精确模式 | temp 0 | 16384 封顶 | 81.1s | 202 tok/s | 40.6KB / 349 path | 0.996 / 0.807 / 0.823 |
| G2 精确 + DRY | temp 0 + DRY | 16384 封顶 | 81.7s | 201 tok/s | 40.8KB / 286 path | 0.996 / 0.802 / 0.819 |
| G3 精确 + DRY + ngram 推测 | temp 0 | 13903 自然闭合 | 71.0s | 196 tok/s | 34.5KB | 0.995 / 0.803 / 0.802 |
| G4 自然模式（推荐） | temp 0.6 + DRY | 12384 自然闭合 | 55.8s | 222 tok/s | 30.1KB / 243 path | 0.996 / 0.829 / 0.822 |

结论：DRY 不掉速；ngram-map-k4v 推测解码在 Vulkan 上无收益（draft 接受率 0.54，均长 3.97，验证开销抵消）；自然模式（temp 0.6 + DRY）最快且自然闭合，为默认推荐。

## 许可

MIT
