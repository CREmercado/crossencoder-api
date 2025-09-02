# === Base Image Block ===
# 1) Use a slim Python 3.11 image to keep the container lightweight while providing Python runtime.
FROM python:3.11-slim

# === Environment Variables Block ===
# 2) PYTHONUNBUFFERED=1 ensures Python output is sent straight to terminal (no buffering).
# 3) PIP_NO_CACHE_DIR=1 prevents pip from caching packages to reduce image size.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# === System Dependencies Block ===
# 4) Update apt package lists and install essential packages:
#    - git: required for fetching code or dependencies.
#    - build-essential: provides compilers and libraries for building Python packages.
# 5) Clean up apt cache to reduce image size.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && \
    rm -rf /var/lib/apt/lists/*

# === Working Directory and Requirements Block ===
# 6) Set /app as the working directory for the container.
WORKDIR /app

# 7) Copy requirements.txt into the container.
COPY requirements.txt .

# 8) Install Python dependencies listed in requirements.txt.
RUN pip install -r requirements.txt

# === Preload Model Block ===
# 9) Run a Python script inline to preload the CrossEncoder model.
#    - This ensures the model is downloaded during image build, avoiding delays at runtime.
RUN python - <<'PY'
from sentence_transformers import CrossEncoder
CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
PY

# === Application Code Block ===
# 10) Copy the main FastAPI application file into the container.
COPY app.py .

# === Network Configuration Block ===
# 11) Expose port 80 for HTTP traffic.
EXPOSE 80

# === Container Startup Command Block ===
# 12) Start the FastAPI app using uvicorn on all interfaces (0.0.0.0) at port 80.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "80"]