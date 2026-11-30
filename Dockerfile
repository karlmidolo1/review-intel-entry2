FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-deps .
COPY config ./config
ENTRYPOINT ["python","-m","review_intel.batch"]
