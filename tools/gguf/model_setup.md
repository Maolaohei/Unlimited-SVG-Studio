# GGUF model setup (markldn/Unlimited-SVG-GGUF)

## Files needed
| file | purpose | size |
|---|---|---|
| `Unlimited-SVG-Q8_0.gguf` | decoder (Q8_0) | ~2.9 GB |
| `mmproj-Unlimited-SVG-F16.gguf` | vision projector (F16) | ~0.79 GB |

## Download
\`\`\`bash
pip install -U "huggingface_hub[hf_xet]"
export HF_HOME=./cache/huggingface
huggingface-cli download markldn/Unlimited-SVG-GGUF Unlimited-SVG-Q8_0.gguf mmproj-Unlimited-SVG-F16.gguf --local-dir models/gguf/markldn
\`\`\`

## Functional verification (the real gate)

Do NOT judge by the \`clip.vision.image_size\` header value: llama.cpp's deepseekocr
loader hard-codes \`image_size=1024\` plus 640px dynamic tiling (2–9 tiles) and
ignores that key at load time. The prebuilt markldn mmproj works as-is on a
current llama.cpp (tested: b12774 Vulkan). Verify behavior instead:

\`\`\`bash
# server must load both files and listen
llama-server -m models/gguf/markldn/Unlimited-SVG-Q8_0.gguf \
  --mmproj models/gguf/markldn/mmproj-Unlimited-SVG-F16.gguf \
  -ngl 999 -fa on -c 32768 --cache-type-k f16 --cache-type-v f16 --port 8080
\`\`\`

\`\`\`python
# a 2048x2048 image must expand to ~1200 prompt tokens (vision tokens present)
import base64, json, urllib.request
img = base64.b64encode(open("input.png","rb").read()).decode()
req = {"model":"x","messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,"+img}},
  {"type":"text","text":"SVG:"}]}],"max_tokens":8,"stream":False}
j = json.loads(urllib.request.urlopen(urllib.request.Request(
  "http://127.0.0.1:8080/v1/chat/completions",
  data=json.dumps(req).encode(), headers={"Content-Type":"application/json"})).read())
print(j["usage"])  # expect prompt_tokens ~= 1200
\`\`\`

Notes:
- Use the OpenAI route (\`/v1/chat/completions\` with \`image_url\`). The legacy
  \`/completion image_data\` route does not expand vision tokens on recent builds.
- \`llama-mtmd-cli\` can crash under MSYS redirection (STATUS_STACK_BUFFER_OVERRUN);
  prefer \`llama-server\`.
- SVG output is drawn on the model's native 1024 grid; scale it to the input
  canvas in your viewer (SVG scales losslessly).
