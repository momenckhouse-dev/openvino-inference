FROM python:3.12-slim 

WORKDIR /inference

COPY requirements.txt .
RUN pip install  --no-cache-dir -r requirements.txt

COPY scripts/ scripts/
RUN python scripts/download_model.py

COPY app/ app/

RUN useradd --system --no-create-home --uid 10001 appuser
USER 10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

