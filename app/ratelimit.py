"""限流：Redis 固定窗口计数器，按调用方标识（API Key / IP）限流。

峰值并发 200 的 SLA 下，单用户 30 req/min 足以防止单点滥用打爆下游 LLM 配额。
"""

import time

from fastapi import HTTPException, Request

from app.config import get_settings
from app.memory import get_redis

_settings = get_settings()


async def rate_limit(request: Request) -> None:
    """FastAPI 依赖：超限抛 429。"""
    caller = request.headers.get("x-api-key") or (request.client.host if request.client else "unknown")
    window = int(time.time() // 60)
    key = f"ratelimit:{caller}:{window}"
    r = get_redis()
    count = await r.incr(key)
    if count == 1:
        await r.expire(key, 120)
    if count > _settings.rate_limit_per_minute:
        raise HTTPException(
            status_code=429,
            detail=f"请求过于频繁，每分钟最多 {_settings.rate_limit_per_minute} 次，请稍后再试",
        )
