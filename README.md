# 海德格尔全集 GA1–100 混合语义索引

一个完全本地运行的哲学文本检索项目：输入中文、英文或德文句子，使用 FTS5 关键词检索与 BGE-M3 多语言向量检索，在 GA1–100 中统一返回候选段落，并显示 GA 卷号、PDF 页码、书内页码、分页 Markdown 文件和原文链接。

由于版权与再分发许可的限制，本上传版不附带海德格尔全集 PDF、分页 Markdown、含有全文内容的 SQLite 索引、可能保留全文信息的衍生索引文件，也不附带通过 BGE-M3 生成的语义向量。使用者应在拥有相应合法使用权的前提下，自行准备本地语料、构建全文索引，并使用 BGE-M3 重新生成语义向量。这里的“生成语义向量”是模型编码/推理过程，并非重新训练 BGE-M3 模型。

## 功能

- FTS5：Unicode 词项检索 + 中文 trigram 检索。
- BGE-M3：本地多语言稠密向量检索。
- 加权 Reciprocal Rank Fusion：统一融合关键词与语义候选。
- 分片全库检索：按 GA 卷/合卷保存索引，再在全库统一排序。
- 本地网页：浏览器输入句子，点击结果即可查看对应 Markdown 页。
- 无需 GPT、无需云端 API；检索与文献文本处理均在本机完成。

## 网页界面预览

![海德格尔全集语义检索网页首页](docs/frontend-screenshot.jpeg)

启动网页后，会看到上面的检索界面：输入句子、释义或概念，选择“混合检索”，点击“开始检索”即可查询。上传版不附带全集 PDF、分页 Markdown 和索引数据；只运行网页启动命令可以看到界面，但要真正返回检索结果，还必须完成下面第 3–6 步。

## 与 Codex 搭配使用

前端网页适合快速检索和浏览候选段落；Codex 则可以在检索结果之上继续完成研究性核验。推荐流程是：

```text
BGE-M3 + FTS5 检索
→ GPT 阅读候选段落
→ 搜索相邻页和同一篇目的相关段落
→ 区分字面命中与语义相关
→ 必要时回查源 PDF
→ 给出卷号、页码和可核验引文
```

这种组合的优势在于分工明确：BGE-M3 和 FTS5 负责扩大召回、寻找措辞不同但概念相近的段落；Codex 负责阅读上下文、判断候选段落在论证中的实际功能，并在 OCR、页码或版本存在疑问时回到本地原文核验。因此，Codex 不只是返回搜索结果，而是把检索工具和研究助手结合起来。需要注意的是，GPT 不能弥补检索阶段完全没有召回的段落；重要问题仍应保留多个候选并进行原文核对。

## 快速开始

### 1. 安装 Python 依赖

需要 Python 3.10 或更高版本。macOS/Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell：

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. 准备模型

默认模型 ID 是 `BAAI/bge-m3`。第一次运行语义检索或生成向量时，`sentence-transformers` 会从 Hugging Face 自动下载模型；也可以先打开 [BGE-M3 模型主页](https://huggingface.co/BAAI/bge-m3) 手动下载。

如果模型已保存到本地，例如 `models/bge-m3`，运行命令时加入：

```bash
--model models/bge-m3
```

也可设置环境变量：

```bash
export HEIDEGGER_MODEL=/path/to/bge-m3
```

BGE-M3 当前模型卡标注为 MIT 许可证；它不是本仓库的一部分，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 3. 放入已经 OCR 的 PDF

把已经带有 OCR/文字层的电子书 PDF 放入 `data/pdf/`。文件名可以保留原名，但 PDF 的文件名应与转换后 Markdown front matter 中的 `source_pdf` 对应。

这个项目的转换工具适合有文字层的 PDF；如果 PDF 是纯扫描图片而没有 OCR 文字层，需要先用 OCR 软件处理。转换前可以用以下命令粗略检查文字层：

```bash
pdftotext data/pdf/your-book.pdf - | head
```

### 4. 将 PDF 转为分页 Markdown

对每个 PDF 执行：

```bash
python tools/extract_pdf_to_paged_markdown.py \
  data/pdf/your-book.pdf \
  data/markdown/ga2_paged.md
```

工具文件是 [tools/extract_pdf_to_paged_markdown.py](tools/extract_pdf_to_paged_markdown.py)。它会：

- 按物理 PDF 页逐页导出文本；
- 保留 `pdf_page` 和可检测到的 `book_page`；
- 为每个物理页生成 `pdf-page-NNN` 稳定锚点；
- 在 Markdown front matter 中保存源 PDF 文件名和页数；
- 尽量修复 OCR/文字层中的断词和换行问题。

输出的 Markdown 应保持每个物理 PDF 页面有如下结构：

```markdown
<a id="pdf-page-112"></a>
## PDF p. 112
<!-- pdf_page: 112; book_page: 93 -->
```

如果需要转换全集，就对每一份 PDF 分别执行一次，并让输出文件名保持 `ga*_paged.md` 格式，例如 `ga2_paged.md`、`ga9_paged.md`、`ga29_30_paged.md`。转换后检查 Markdown 的页数、页锚点和 UTF-8 可读性。

本仓库不提供全集 PDF 和生成后的 Markdown。请自行取得并确认其使用、复制和再分发权利。

### 5. 建立基础 SQLite 索引

```bash
python tools/build_heidegger_markdown_index.py \
  data/markdown \
  data/pdf \
  data/index/heidegger_ga.sqlite
```

### 6. 建立 GA1–100 混合索引

这一步会为每个卷或合卷生成一个 SQLite + NPY 分片。BGE-M3 在 CPU 上生成全库向量可能需要较长时间；已有别人生成好的分片时，可以直接把它们放进 `data/index/hybrid_full/`，并确保存在 `MANIFEST.json`。

```bash
python tools/build_full_hybrid_index.py \
  data/index/heidegger_ga.sqlite \
  data/index/hybrid_full \
  --model BAAI/bge-m3 \
  --device cpu \
  --batch-size 4
```

只构建部分卷的例子：

```bash
python tools/build_full_hybrid_index.py \
  data/index/heidegger_ga.sqlite \
  data/index/hybrid_full \
  --volumes 2 9 65
```

### 7. 启动前端网页

上面第 1–6 步是“第一次准备项目”。准备完成以后，每次启动网页只需要在项目目录执行：

```bash
cd 海德格尔全集混合语义索引项目_ed3
source .venv/bin/activate
python web/server.py
```

终端出现“海德格尔全集检索网页已启动”后，打开 <http://127.0.0.1:8765>。终端窗口需要保持打开；要停止网页，在终端按 `Control-C`。

网页默认从以下位置读取：

- Markdown：`data/markdown/`
- 全库 manifest：`data/index/hybrid_full/MANIFEST.json`
- 模型：`BAAI/bge-m3`

如果目录不同，可以设置：

```bash
export HEIDEGGER_MARKDOWN_ROOT=/path/to/markdown
export HEIDEGGER_MANIFEST=/path/to/hybrid_full/MANIFEST.json
export HEIDEGGER_MODEL=/path/to/bge-m3
python web/server.py 8765
```

## 命令行检索

```bash
python tools/search_heidegger_hybrid_full.py \
  '焦虑没有确定对象，却使世界整体失去意义' \
  --manifest data/index/hybrid_full/MANIFEST.json \
  --mode hybrid \
  --limit 10 \
  --model BAAI/bge-m3 \
  --device cpu
```

`--mode` 可选 `hybrid`、`dense`、`fts`。正式引用仍须回到对应分页 Markdown 和源 PDF 核验；语义相似度不是哲学解释正确性的证明。

## 许可证范围

本仓库 `LICENSE` 中的 MIT 许可证只覆盖本项目原创代码。BGE-M3、PyTorch、sentence-transformers 及用户自行准备的全集文本/PDF 各自遵循自己的许可证或版权条件。
