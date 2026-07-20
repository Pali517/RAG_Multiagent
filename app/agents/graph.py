"""LangGraph 编排：把各 Agent 节点连成带条件分支与自修复回环的工作流。

拓扑：
                        ┌─────────┐
    query ──► router ──►│ vision? │──是──► vision ──► END
                        └────┬────┘
                             │否
                        ┌───────────────────┐
                        │ general/chitchat? │──是──► chitchat ──► END
                        └────────┬──────────┘
                                 │否
                        retriever
                             │
                     ┌───────┴───────┐
                     │ 有命中?        │─否─► fallback ──► END
                     └───────┬───────┘
                             │是
                          expert
                             │
                          generate ◄───────┐
                             │             │（未通过且重试<2）
                          verifier ────────┘
                             │通过 / 重试耗尽
                            END
"""

try:
    import langchain

    if not hasattr(langchain, "debug"):
        langchain.debug = False
except ImportError:
    pass

from langgraph.graph import END, StateGraph

from app.agents.state import AgentState, Intent
from app.agents.nodes import (
    answer_node,
    chitchat_node,
    expert_node,
    fallback_node,
    retriever_node,
    router_node,
    verifier_node,
    vision_node,
)

MAX_REGENERATE = 2  # 校验失败最多重生成次数，防止死循环烧钱


def _after_router(state: AgentState) -> str:
    if state["intent"] == Intent.VISION.value:
        return "vision"
    if state["intent"] in {Intent.CHITCHAT.value, Intent.GENERAL.value}:
        return "chitchat"
    return "retriever"


def _after_retriever(state: AgentState) -> str:
    return "expert" if state["documents"] else "fallback"


def _after_verifier(state: AgentState) -> str:
    if state["verified"] or state.get("regenerate_count", 0) >= MAX_REGENERATE:
        return END
    return "answer"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("vision", vision_node)
    g.add_node("chitchat", chitchat_node)
    g.add_node("retriever", retriever_node)
    g.add_node("fallback", fallback_node)
    # 节点名不能与状态键重名（"answer" 是 AgentState 的键），故节点命名为 generate
    g.add_node("generate", answer_node)
    g.add_node("expert", expert_node)
    g.add_node("verifier", verifier_node)

    g.set_entry_point("router")
    g.add_conditional_edges("router", _after_router, {
        "vision": "vision",
        "chitchat": "chitchat",
        "retriever": "retriever",
    })
    g.add_edge("vision", END)
    g.add_edge("chitchat", END)
    g.add_conditional_edges("retriever", _after_retriever, {"expert": "expert", "fallback": "fallback"})
    g.add_edge("fallback", END)
    g.add_edge("expert", "generate")
    g.add_edge("generate", "verifier")
    # 分支键 "answer"（重生成）映射到 generate 节点
    g.add_conditional_edges("verifier", _after_verifier, {END: END, "answer": "generate"})
    return g.compile()


# 模块级单例：图编译一次，全进程复用
agent_graph = build_graph()
