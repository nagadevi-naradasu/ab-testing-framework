# Use official Python slim image for a lightweight container
FROM python:3.11-slim

# Set environment variables to prevent Python from writing .pyc files
# and to ensure output is flushed immediately (important for logging)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies required by some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 -r requirements.txt

# Copy all project files into the container
# (volumes in docker-compose.yml will override these at runtime)
COPY . .

# Create output directories in the container image
RUN mkdir -p /app/output/plots

# Default command: run the analysis pipeline
CMD ["python", "src/analysis.py"]
