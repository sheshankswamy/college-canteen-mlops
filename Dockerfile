FROM python:3.12-slim

WORKDIR /app

# Copy requirements and install before copying code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application, source code, and model artifacts
COPY app app/
COPY src src/
COPY models models/

ENV PYTHONPATH="/app/src:/app"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
