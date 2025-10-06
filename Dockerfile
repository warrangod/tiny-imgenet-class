# Multi-stage build for TensorFlow GPU with uv package manager
FROM tensorflow/tensorflow:latest-gpu as builder

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Set environment variables for uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

# Copy dependency files first for better caching
COPY pyproject.toml ./

# Install dependencies in a separate layer (no project install)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --no-install-project

# Copy the entire project
COPY . .

# Install the project
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# Final stage
FROM tensorflow/tensorflow:latest-gpu

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 -s /bin/bash appuser

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy project files
COPY --chown=appuser:appuser . .

# Set PATH to use virtual environment
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Create necessary directories
RUN mkdir -p /app/data /app/logs /app/checkpoints /app/notebooks && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose Jupyter and TensorBoard ports
EXPOSE 8888 6006

# Default command
CMD ["/bin/bash"]
