"""会话记忆：基于 Redis 的多轮对话历史，带 TTL 自动过期。"""

import json

import redis.asyncio as aioredis

from app.config import get_settings
from app.observability import ACTIVE_SESSIONS

_settings = get_settings()
_pool: aioredis.Redis | None = None


def get_redis() -> aioredis.Redis:
    global _pool
    if _pool is None:
        _pool = aioredis.from_url(_settings.redis_url, decode_responses=True)
    return _pool


def _key(session_id: str) -> str:
    return f"session:{session_id}:history"


async def get_history(session_id: str) -> list[dict[str, str]]:
    raw = await get_redis().get(_key(session_id))
    if not raw:
        return []
    return json.loads(raw)


async def append_turn(session_id: str, user_msg: str, assistant_msg: str) -> None:
    history = await get_history(session_id)
    is_new = not history
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": assistant_msg})
    # 只保留最近 N 轮，控制上下文长度与存储成本
    max_msgs = _settings.max_history_turns * 2
    history = history[-max_msgs:]
    await get_redis().set(_key(session_id), json.dumps(history, ensure_ascii=False),
                          ex=_settings.session_ttl_seconds)
    if is_new:
        ACTIVE_SESSIONS.inc()


async def clear_history(session_id: str) -> None:
    await get_redis().delete(_key(session_id))
