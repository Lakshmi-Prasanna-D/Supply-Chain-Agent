FROM python:3.11-slim

WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Set PYTHONPATH so absolute imports work
ENV PYTHONPATH=/app
# Default path to the mocked data
ENV DATA_PATH=/app/data/DataCoSupplyChainDataset.csv

# Expose port from FastAPI
EXPOSE 8000

# Start Uvicorn pointing to server.app
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
