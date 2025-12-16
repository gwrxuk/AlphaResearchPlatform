# Alpha Research Platform - Makefile
# ====================================

.PHONY: help build run stop clean dev test logs shell jupyter prod

# Default target
help:
	@echo "============================================"
	@echo "  Alpha Research Platform - Commands"
	@echo "============================================"
	@echo ""
	@echo "  make build      - Build Docker image"
	@echo "  make run        - Run the platform"
	@echo "  make stop       - Stop all containers"
	@echo "  make clean      - Remove containers & images"
	@echo "  make dev        - Run in development mode"
	@echo "  make test       - Run tests"
	@echo "  make logs       - View container logs"
	@echo "  make shell      - Open shell in container"
	@echo "  make jupyter    - Start Jupyter notebook"
	@echo "  make prod       - Run production stack"
	@echo ""

# Build the Docker image
build:
	@echo "Building Alpha Research Platform..."
	docker-compose build

# Run the platform
run:
	@echo "Starting Alpha Research Platform..."
	docker-compose up -d alpha-platform
	@echo ""
	@echo "✓ Platform is running at http://localhost:8000"
	@echo ""

# Stop all containers
stop:
	@echo "Stopping containers..."
	docker-compose down

# Clean up everything
clean:
	@echo "Cleaning up..."
	docker-compose down -v --rmi local
	docker system prune -f

# Development mode with hot reload
dev:
	@echo "Starting in development mode..."
	docker-compose --profile dev up alpha-dev
	
# Run tests
test:
	@echo "Running tests..."
	docker-compose run --rm alpha-platform pytest tests/ -v

# View logs
logs:
	docker-compose logs -f alpha-platform

# Open shell in container
shell:
	docker-compose exec alpha-platform /bin/bash

# Start Jupyter notebook
jupyter:
	@echo "Starting Jupyter notebook..."
	docker-compose --profile research up -d jupyter
	@echo ""
	@echo "✓ Jupyter is running at http://localhost:8888"
	@echo ""

# Production stack with Redis
prod:
	@echo "Starting production stack..."
	docker-compose --profile production up -d
	@echo ""
	@echo "✓ Production stack is running"
	@echo "  - Platform: http://localhost:8000"
	@echo "  - Redis: localhost:6379"
	@echo ""

# Quick start - build and run
quickstart: build run
	@echo "✓ Quick start complete!"

# Local development without Docker
local:
	@echo "Starting local development server..."
	pip install -r requirements.txt
	uvicorn app.main:app --reload --port 8000

# Generate sample data
data:
	docker-compose run --rm alpha-platform python scripts/generate_sample_data.py

# Run backtest example
backtest:
	docker-compose run --rm alpha-platform python scripts/run_backtest.py

# Check code quality
lint:
	docker-compose run --rm alpha-platform flake8 alpha/ app/ --max-line-length 100

# Format code
format:
	docker-compose run --rm alpha-platform black alpha/ app/ tests/
	docker-compose run --rm alpha-platform isort alpha/ app/ tests/

