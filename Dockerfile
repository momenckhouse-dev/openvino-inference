FROM python:3.12-slim 

WORKDIR /inference

COPY requirements.txt .
RUN pip install  --no-cache-dir -r requirements.txt

COPY scripts/ scripts/
RUN python scripts/download_model.py

COPY app/ app/

RUN useradd --system --no-create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

