# ==========================================
# Production Dockerfile for Backend API
# ==========================================
FROM python:3.11-slim

# Set environment variables for Python in containers
ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PORT=8000

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy required application and model files
COPY api.py engine.py model.json ./

# Create a non-root system user for security
RUN useradd --create-home --shell /bin/bash appuser &&     chown -R appuser:appuser /app
USER appuser

# Document exposed container port
EXPOSE 8000

# Health check to ensure API is ready
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3     CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:' + str(__import__('os').environ.get('PORT', 8000)) + '/health')" || exit 1

# Start Uvicorn dynamically binding to PORT (supports cloud platforms like Render / Railway / Cloud Run)
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port "]
