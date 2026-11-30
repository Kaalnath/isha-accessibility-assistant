FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/isha

COPY app/requirements.txt ./app/
RUN pip install -r app/requirements.txt

COPY app ./app

RUN useradd --system --no-create-home isha && mkdir -p /srv/isha/models && chown -R isha /srv/isha
USER isha

EXPOSE 8000

# Production server (gunicorn), not the Flask development server.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--threads", "4", "--timeout", "60", "--access-logfile", "-", "app.main:create_app()"]
