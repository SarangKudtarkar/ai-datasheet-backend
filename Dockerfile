FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY knowledge knowledge
RUN useradd -m appuser && mkdir models logs && chown appuser logs
USER appuser
EXPOSE 5000
HEALTHCHECK --interval=30s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5000"]
