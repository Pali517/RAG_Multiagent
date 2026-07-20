"""文档分块：Markdown 感知的层级分块策略。

- 按标题层级切分，保留 "父标题路径" 作为上下文前缀（提升召回后可读性与可追溯性）
- 超长段落按 token 数二次切分并保留 overlap
- 每个 chunk 生成内容哈希，用于增量摄取时跳过未变更内容
"""

import hashlib
import re
from dataclasses import dataclass, field

import tiktoken

from app.config import get_settings

_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    text: str                      # 参与 embedding / 检索的完整文本（含标题路径前缀）
    doc_id: str                    # 来源文档标识（相对路径）
    title_path: str                # 如 "GPU 选型指南 > A100 vs H100"
    chunk_hash: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.chunk_hash:
            self.chunk_hash = hashlib.sha256(
                f"{self.doc_id}|{self.text}".encode("utf-8")
            ).hexdigest()[:16]


def _token_len(text: str) -> int:
    return len(_enc.encode(text))


def _split_by_tokens(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按 token 数硬切分，优先在句子边界断开。"""
    sentences = re.split(r"(?<=[。！？!?；;\n])", text)
    sentences = [s for s in sentences if s.strip()]
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        sent_len = _token_len(sent)
        if buf_len + sent_len > chunk_size and buf:
            pieces.append("".join(buf))
            # 保留尾部句子作为 overlap，维持语义连续性
            while buf and buf_len > overlap:
                dropped = buf.pop(0)
                buf_len -= _token_len(dropped)
        buf.append(sent)
        buf_len += sent_len
    if buf:
        pieces.append("".join(buf))
    return pieces


def chunk_markdown(content: str, doc_id: str, metadata: dict | None = None) -> list[Chunk]:
    """Markdown 层级分块入口。"""
    settings = get_settings()
    metadata = metadata or {}

    # 按标题切分为 (标题路径, 正文) 分节
    heading_re = re.compile(r"^(#{1,4})\s+(.*)$", re.MULTILINE)
    sections: list[tuple[str, str]] = []
    title_stack: list[tuple[int, str]] = []
    last_pos = 0
    last_path = ""

    for m in heading_re.finditer(content):
        body = content[last_pos : m.start()].strip()
        if body:
            sections.append((last_path, body))
        level, title = len(m.group(1)), m.group(2).strip()
        # 维护标题栈形成路径
        while title_stack and title_stack[-1][0] >= level:
            title_stack.pop()
        title_stack.append((level, title))
        last_path = " > ".join(t for _, t in title_stack)
        last_pos = m.end()
    tail = content[last_pos:].strip()
    if tail:
        sections.append((last_path, tail))

    chunks: list[Chunk] = []
    for title_path, body in sections:
        prefix = f"【{title_path}】\n" if title_path else ""
        if _token_len(prefix + body) <= settings.chunk_size:
            chunks.append(Chunk(text=prefix + body, doc_id=doc_id,
                                title_path=title_path, metadata=dict(metadata)))
        else:
            for piece in _split_by_tokens(body, settings.chunk_size - _token_len(prefix),
                                          settings.chunk_overlap):
                chunks.append(Chunk(text=prefix + piece, doc_id=doc_id,
                                    title_path=title_path, metadata=dict(metadata)))
    return chunks
