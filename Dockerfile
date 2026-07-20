FROM python:3.11-slim

WORKDIR /app

# 先装依赖以利用构建缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# 生产环境：4 worker 支撑峰值并发 200（IO 密集，配合异步处理）
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
