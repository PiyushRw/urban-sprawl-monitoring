FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.deploy.txt .
RUN pip install --upgrade pip && pip install -r requirements.deploy.txt

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "streamlit run src/urban_sprawl/dashboard.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
