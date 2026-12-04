# The operator supplies an immutable python:3.11-slim image digest at build time.
ARG PYTHON_IMAGE
FROM ${PYTHON_IMAGE}
WORKDIR /opt
COPY deploy/python-tools/requirements.txt /opt/requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r /opt/requirements.txt
COPY src/insrc/tool_server/worker.py /opt/insrc-worker.py
# Windows/WSL build-context modes may be owner-only; make the script readable
# by the non-root runtime user without allowing it to modify the worker.
RUN chmod 0444 /opt/insrc-worker.py
ENV INSRC_CONTAINER_WORKER=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
USER 65532:65532
WORKDIR /work
ENTRYPOINT ["python", "-u", "/opt/insrc-worker.py"]
