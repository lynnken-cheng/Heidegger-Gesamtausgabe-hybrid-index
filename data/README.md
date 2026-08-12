# 数据目录

本仓库不附带海德格尔全集 PDF、分页 Markdown 或生成后的向量索引。

- `pdf/`：先把已经带 OCR/文字层的电子书 PDF 放在这里。
- `markdown/`：用 `tools/extract_pdf_to_paged_markdown.py` 从 PDF 生成分页 Markdown；生成后保存 `ga*_paged.md` 文件。
- `index/`：保存本地生成的 SQLite 基础索引和 GA 分片混合索引。

这些目录中的文本和 PDF 可能受到版本或版权限制。文件从何处下载，并不等于你获得了公开再分发许可；公开发布前请确认你拥有相应的使用和再分发权利。若无法确认，建议只在本地保存，不要把 PDF、Markdown、含全文的 SQLite 或由文本生成的索引上传到公共仓库。
