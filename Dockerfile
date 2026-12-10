FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libeccodes0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py stormlab_sim.py ./
COPY tests ./tests
RUN python -m unittest discover -s tests -p 'test_stormlab_sim.py' -v
ENV PORT=8000
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}
