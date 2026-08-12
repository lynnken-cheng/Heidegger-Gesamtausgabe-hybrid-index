# 第三方组件与资料说明

## BGE-M3

本项目默认使用 `BAAI/bge-m3` 生成多语言语义向量。模型不随本仓库分发；首次运行时可由 `sentence-transformers` 从 Hugging Face 下载，或手动下载到本地后通过 `--model` 或 `HEIDEGGER_MODEL` 指定路径。

- 模型主页：https://huggingface.co/BAAI/bge-m3
- 当前模型卡标注许可证：MIT
- 模型维度：1024；最大序列长度：8192
- 论文：Chen et al., “BGE M3-Embedding,” arXiv:2402.03216

模型权利和许可证由模型发布者负责。本项目的 `LICENSE` 只适用于本仓库原创代码，不替代 BGE-M3 的许可证或其上游依赖的许可证。

## 海德格尔全集文本与 PDF

本仓库不包含全集 PDF、译文 Markdown 或由它们生成的索引。用户应自行取得、核验并承担这些资料的版权和再分发责任。
