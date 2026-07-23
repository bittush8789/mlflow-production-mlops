# MLflow Production-Level Hands-On Practice Project (MLOps)

## Overview

A production-ready MLOps project demonstrating **MLflow Experiment Tracking**, **Model Registry**, **PostgreSQL Backend Store**, and **MinIO Artifact Storage** using Docker containers.

This project showcases how to build a persistent MLflow platform where experiment metadata, models, and artifacts survive container restarts and recreations.

## Tech Stack

* MLflow
* Python
* Scikit-Learn
* PostgreSQL
* MinIO
* Docker
* Docker Compose
* Git & GitHub

## Architecture

```text
Training Pipeline
      │
      ▼
MLflow Tracking Server
      │
      ├── PostgreSQL
      │
      └── MinIO
      │
      ▼
Model Registry
```

## Features

* Experiment Tracking
* Parameter Logging
* Metric Logging
* Model Versioning
* Model Registry
* Artifact Management
* Persistent Storage
* Dockerized Deployment
* Production-Oriented Architecture

## Project Structure

```text
mlflow-production-lab/
│
├── data/
├── src/
├── postgres-data/
├── minio-data/
├── mlflow-data/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone <repository-url>

cd mlflow-production-lab

docker-compose up -d

python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt

python src/train.py
```

## Access

```text
MLflow UI  : http://localhost:5000
MinIO UI   : http://localhost:9001
```

## Skills Demonstrated

* MLflow Tracking
* MLflow Model Registry
* Experiment Management
* Model Lifecycle Management
* Docker & Containerization
* PostgreSQL Integration
* MinIO Integration
* Production MLOps Practices

## Future Enhancements

* GitHub Actions CI/CD
* Kubernetes Deployment
* KServe Model Serving
* Prometheus Monitoring
* Grafana Dashboards
* Evidently AI Monitoring

## License

MIT License
