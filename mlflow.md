# MLflow Production-Level Hands-On Practice Project (MLOps)

## Objective

Build a production-ready Machine Learning Experiment Tracking and Model Registry platform using:

- Python
- Scikit-Learn
- MLflow
- PostgreSQL
- MinIO (S3 Compatible Storage)
- Docker
- Docker Compose
- Git
- GitHub

---

# Architecture

```text
Developer
    │
    ▼
GitHub
    │
    ▼
Training Code
    │
    ▼
MLflow Tracking Server
    │
    ├── Parameters
    ├── Metrics
    ├── Artifacts
    └── Model Registry
    │
    ├── PostgreSQL
    │
    └── MinIO
    │
    ▼
Production Model Registry
```

---

# Project Structure

```text
mlflow-production-lab/
│
├── data/
│   └── house_prices.csv
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── postgres-data/
├── minio-data/
├── mlflow-data/
│
├── docker-compose.yml
├── requirements.txt
├── Dockerfile
│
└── README.md
```

---

# Dataset

## data/house_prices.csv

```csv
area,bedrooms,bathrooms,age,price
1200,2,2,10,4500000
1500,3,2,5,6000000
1800,3,3,4,7500000
2200,4,3,2,9000000
2500,4,4,1,11000000
1300,2,2,8,5000000
1600,3,2,6,6500000
2000,3,3,3,8000000
2400,4,3,2,10000000
2800,5,4,1,12500000
```

---

# Step 1: Install Docker

```bash
sudo apt update

sudo apt install docker.io -y

sudo systemctl enable docker

sudo systemctl start docker

docker --version
```

---

# Step 2: Install Docker Compose

```bash
sudo apt install docker-compose -y

docker-compose --version
```

---

# Step 3: Create Project

```bash
mkdir mlflow-production-lab

cd mlflow-production-lab
```

---

# Step 4: Create Persistent Directories

```bash
mkdir -p data

mkdir -p src

mkdir -p postgres-data

mkdir -p minio-data

mkdir -p mlflow-data
```

---

# Step 5: Create Docker Compose

## docker-compose.yml

```yaml
version: "3.9"

services:

  postgres:
    image: postgres:15

    container_name: mlflow-postgres

    environment:
      POSTGRES_USER: mlflow
      POSTGRES_PASSWORD: mlflow123
      POSTGRES_DB: mlflowdb

    volumes:
      - ./postgres-data:/var/lib/postgresql/data

    ports:
      - "5432:5432"

  minio:
    image: minio/minio

    container_name: minio

    command: server /data --console-address ":9001"

    environment:
      MINIO_ROOT_USER: admin
      MINIO_ROOT_PASSWORD: password123

    volumes:
      - ./minio-data:/data

    ports:
      - "9000:9000"
      - "9001:9001"

  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.14.1

    container_name: mlflow

    depends_on:
      - postgres
      - minio

    ports:
      - "5000:5000"

    command: >
      mlflow server
      --host 0.0.0.0
      --port 5000
      --backend-store-uri postgresql://mlflow:mlflow123@postgres:5432/mlflowdb
      --default-artifact-root /mlflow

    volumes:
      - ./mlflow-data:/mlflow
```

---

# Step 6: Start MLflow Platform

```bash
docker-compose up -d
```

Verify:

```bash
docker ps
```

---

# Step 7: Install Python Dependencies

## requirements.txt

```txt
mlflow==2.14.1
pandas
numpy
scikit-learn
joblib
psycopg2-binary
boto3
```

Install:

```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

---

# Step 8: Configure MLflow Tracking URI

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
```

Permanent:

```bash
echo 'export MLFLOW_TRACKING_URI=http://localhost:5000' >> ~/.bashrc

source ~/.bashrc
```

---

# Step 9: Create Training Script

## src/train.py

```python
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("house-price-prediction")

df = pd.read_csv("data/house_prices.csv")

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

with mlflow.start_run():

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mlflow.log_param(
        "n_estimators",
        100
    )

    mlflow.log_param(
        "max_depth",
        5
    )

    mlflow.log_metric(
        "mae",
        mae
    )

    mlflow.sklearn.log_model(
        model,
        "model"
    )

    print("MAE:", mae)
```

---

# Step 10: Train Model

```bash
python src/train.py
```

---

# Step 11: Access MLflow UI

```text
http://localhost:5000
```

Verify:

- Experiment
- Parameters
- Metrics
- Artifacts
- Model

---

# Step 12: Register Model

MLflow UI

```text
Experiments
      │
      ▼
Model Artifact
      │
      ▼
Register Model
      │
      ▼
house-price-model
```

---

# Step 13: Create Prediction Script

## src/predict.py

```python
import pandas as pd
import mlflow.pyfunc

mlflow.set_tracking_uri(
    "http://localhost:5000"
)

model = mlflow.pyfunc.load_model(
    "models:/house-price-model/latest"
)

sample = pd.DataFrame({
    "area":[1700],
    "bedrooms":[3],
    "bathrooms":[2],
    "age":[4]
})

prediction = model.predict(sample)

print(prediction)
```

---

# Step 14: Run Prediction

```bash
python src/predict.py
```

---

# Step 15: Verify Persistence

Restart containers:

```bash
docker restart mlflow

docker restart mlflow-postgres

docker restart minio
```

Open:

```text
http://localhost:5000
```

All data remains available.

---

# Step 16: Delete Container Test

Delete:

```bash
docker rm -f mlflow
```

Recreate:

```bash
docker-compose up -d
```

Experiments remain because:

```text
postgres-data/
minio-data/
mlflow-data/
```

are stored on Ubuntu host.

---

# Backup Strategy

Create backup:

```bash
tar -czvf mlflow-backup.tar.gz \
postgres-data \
minio-data \
mlflow-data
```

Restore:

```bash
tar -xzvf mlflow-backup.tar.gz
```

---

# Production Best Practices

## Experiment Tracking

- Track Parameters
- Track Metrics
- Track Models
- Track Dataset Version
- Track Source Code

## Model Registry

```text
Development
      │
      ▼
Staging
      │
      ▼
Production
      │
      ▼
Archived
```

## Storage

```text
Learning:
    PostgreSQL + MinIO

Production:
    PostgreSQL RDS + AWS S3
```

---

# Enterprise Production Architecture

```text
GitHub
   │
   ▼
GitHub Actions
   │
   ▼
Model Training
   │
   ▼
MLflow Tracking Server
   │
   ├── PostgreSQL
   ├── MinIO / AWS S3
   └── Model Registry
   │
   ▼
Docker Image
   │
   ▼
Kubernetes
   │
   ▼
KServe
   │
   ▼
Prometheus
   │
   ▼
Grafana
```

---

# Skills Covered

- MLflow Tracking
- MLflow Experiments
- MLflow Model Registry
- Artifact Management
- PostgreSQL Integration
- MinIO Integration
- Docker
- Docker Compose
- Model Versioning
- Production MLOps Architecture
- Backup & Recovery
- Reproducible ML Workflows
