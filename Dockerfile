FROM python:3.10-slim

WORKDIR /app

# Cài các gói hệ thống cần thiết cho OpenCV & nén video H.264
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY src/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . /app

# Cho phép lắng nghe kết nối ngoài container trên cổng 8501
ENV HOST=0.0.0.0
ENV PORT=8501
EXPOSE 8501

CMD ["python", "src/web_server.py"]