"""RAG+ 多 Agent 智能客服平台。"""

import langchain_core.globals as langchain_globals


_original_get_debug = langchain_globals.get_debug


def _safe_get_debug() -> bool:
    try:
        return _original_get_debug()
    except AttributeError as e:
        if "debug" not in str(e):
            raise
        return False


langchain_globals.get_debug = _safe_get_debug
langchain_globals.set_debug(False)

__version__ = "1.0.0"
