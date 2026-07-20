"""RAG 质量评估脚本：检索命中率 + LLM 裁判打分答案质量。

用法：
    python -m scripts.evaluate

评估集为 data/eval/golden_qa.json，每条含 question / expected_doc / expected_keywords。
输出两组指标：
- 检索指标：hit@5（期望文档是否进入重排后 top5）
- 答案指标：关键词覆盖率 + LLM 裁判 1~5 分（qwen-plus 充当裁判）
"""

import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.observability import setup_logging
from app.llm import chat
from app.agents.graph import agent_graph
from app.rag.retriever import bm25_index, hybrid_retrieve

_settings = get_settings()

_JUDGE_PROMPT = """你是评估裁判。根据参考要点判断客服回答质量，输出 JSON：
{"score": 1-5 的整数, "reason": "一句话理由"}
5=完全正确且完整；3=部分正确；1=错误或答非所问。"""


async def eval_one(case: dict) -> dict:
    question = case["question"]

    # 1) 检索评估
    docs = await hybrid_retrieve(question)
    hit = any(case["expected_doc"] in d.doc_id for d in docs)

    # 2) 端到端答案评估
    result = await agent_graph.ainvoke({
        "query": question, "history": [], "session_id": "eval", "regenerate_count": 0,
    })
    answer = result.get("answer", "")
    keywords = case.get("expected_keywords", [])
    kw_cov = (sum(1 for k in keywords if k in answer) / len(keywords)) if keywords else 1.0

    judge_raw = await chat(
        model=_settings.llm_expert_model,
        messages=[
            {"role": "system", "content": _JUDGE_PROMPT},
            {"role": "user", "content": (
                f"问题：{question}\n参考要点：{json.dumps(keywords, ensure_ascii=False)}\n"
                f"客服回答：{answer}"
            )},
        ],
        temperature=0.0, json_mode=True, max_tokens=128,
    )
    try:
        judge = json.loads(judge_raw)
    except json.JSONDecodeError:
        judge = {"score": 0, "reason": "judge parse error"}

    return {"question": question, "retrieval_hit": hit,
            "keyword_coverage": round(kw_cov, 2), "judge_score": judge.get("score", 0),
            "judge_reason": judge.get("reason", "")}


async def main() -> None:
    setup_logging()
    bm25_index.rebuild()
    cases = json.loads(Path("data/eval/golden_qa.json").read_text(encoding="utf-8"))

    results = []
    for case in cases:  # 串行执行，避免评估时打爆 LLM 限流
        r = await eval_one(case)
        results.append(r)
        print(f"[hit@5={r['retrieval_hit']}] [kw={r['keyword_coverage']}] "
              f"[judge={r['judge_score']}] {r['question']}")

    n = len(results)
    print("\n===== 汇总 =====")
    print(f"检索 hit@5    : {sum(r['retrieval_hit'] for r in results) / n:.1%}")
    print(f"关键词覆盖率  : {sum(r['keyword_coverage'] for r in results) / n:.1%}")
    print(f"裁判平均分    : {sum(r['judge_score'] for r in results) / n:.2f} / 5")
    Path("data/eval/report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("明细已写入 data/eval/report.json")


if __name__ == "__main__":
    asyncio.run(main())
