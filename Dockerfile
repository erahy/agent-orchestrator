# The failure demo by default; `python -m orchestrator run "<objective>"` with ORCH_* variables set.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --uid 10001 app

COPY pyproject.toml README.md constraints.txt /src/
COPY src /src/src
RUN pip install --no-cache-dir -c /src/constraints.txt /src && rm -rf /src

USER app
WORKDIR /home/app

CMD ["python", "-m", "orchestrator.demo"]
