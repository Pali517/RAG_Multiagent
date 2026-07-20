"""知识库摄取 CLI。

用法：
    python -m scripts.run_ingest [知识库目录]

默认摄取 data/knowledge_base。需要 Milvus 与 DashScope API Key 可用。
"""

import asyncio
import sys

from app.observability import setup_logging
from app.rag.ingest import ingest_directory


async def main() -> None:
    setup_logging()
    kb_dir = sys.argv[1] if len(sys.argv) > 1 else "data/knowledge_base"
    stats = await ingest_directory(kb_dir)
    print(f"摄取完成: {stats}")


if __name__ == "__main__":
    asyncio.run(main())
