# GateXer dashboard: CPU-only image. The trained models are fetched (and checksum-verified) at build time.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY dashboard/requirements.txt dashboard/requirements.txt
RUN pip install --no-cache-dir -r dashboard/requirements.txt

COPY --chown=app:app .streamlit .streamlit
COPY --chown=app:app gatexer gatexer
COPY --chown=app:app dashboard dashboard
RUN chown app:app /app
USER app
RUN python dashboard/fetch_assets.py

EXPOSE 8501
HEALTHCHECK --interval=30s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
