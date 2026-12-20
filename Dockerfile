FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -u 10001 -m app && mkdir /app/state && chown app:app /app/state
COPY patentiq patentiq
COPY data data
USER app
EXPOSE 8000
CMD ["uvicorn","patentiq.api:create_app","--factory","--host","0.0.0.0","--port","8000"]
