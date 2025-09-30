# EE547 Homework 2: HTTP Services, ML Embeddings, and AWS Fundamentals

**Name:** Yue Xu  
**USC Email:** yxu26506@usc.edu

---

## Environment
- Windows 11 + WSL2 (Ubuntu 22.04)
- Docker Desktop (running)
- Python 3.12 on WSL (Problem 3 uses `venv`)
- AWS CLI configured via `aws configure`
- PyTorch available for Problem 2
- Only AWS SDK used is `boto3`

---

## Repository Layout
```
ee547-hw2-YueXu/
├── problem1/
│   ├── arxiv_server.py
│   ├── Dockerfile
│   ├── build.sh
│   ├── run.sh
│   ├── test.sh
│   └── sample_data/
│       └── papers.json
├── problem2/
│   ├── train_embeddings.py
│   ├── Dockerfile
│   ├── build.sh
│   ├── run.sh
│   └── requirements.txt
├── problem3/
│   ├── aws_inspector.py
│   ├── requirements.txt      # boto3>=1.26.0
│   └── test.sh
└── README.md
```

---

## Problem 1: ArXiv API Server

### Run (containerized)
```bash
cd problem1
./build.sh
./run.sh
```

### Quick Test
```bash
cd problem1
./test.sh           # basic checks for /papers, /search, /stats, 404 handling
```

**Notes**
- Server default: `http://localhost:8081`
- Endpoints (examples):  
  - `GET /papers`  
  - `GET /papers/{arxiv_id}`  
  - `GET /search?q=transformer`  
  - `GET /stats`

---

## Problem 2: Embedding Trainer (ML)

### Run (containerized)
```bash
cd problem2
./build.sh
./run.sh ../problem1/sample_data/papers.json output/
```

### Run (host Python)
```bash
cd problem2
pip install -r requirements.txt
python train_embeddings.py ../problem1/sample_data/papers.json output/ [--epochs 50] [--batch_size 32]
```

### Outputs (in `output/`)
- `model.pt` – trained autoencoder weights  
- `embeddings.pt` – learned word embeddings  
- `vocab.json` – word↔index mapping (**UNK at index 0**)  
- `training_log.json` – epochs, loss, timestamps

### Brief Architecture
- **Input representation:** bag-of-words / index sequences over V=5000 vocabulary.  
- **Model:** lightweight autoencoder  
  - Embedding dim: **64**  
  - Hidden dim: **256**  
- **Training:** Adam, default **epochs=50**, **batch=32** (configurable).

### Experiment Notes

To validate the configuration with a **5,000-word** vocabulary, I ran a small experiment:

- **Dataset:** 150 arXiv paper abstracts (same preprocessing as the main pipeline).
- **Training setup:** `epochs = 200`, `batch = 64`; all other hyperparameters kept at defaults.
- **Results (to be filled after run):**
  - Trainable parameters: **1301961**
  - Total wall-clock time: **27.3 seconds**
  - Final total loss: **0.010258**


---

## Problem 3: AWS Resource Inspector
### Prerequisites
```bash
aws configure   # set Access Key / Secret / default region
```
**Minimal permissions** (read-only):  
`sts:GetCallerIdentity`, `iam:ListUsers`, `iam:GetUser`, `iam:ListAttachedUserPolicies`,  
`ec2:DescribeInstances`, `ec2:DescribeImages`, `ec2:DescribeSecurityGroups`,  
`s3:ListAllMyBuckets`, `s3:GetBucketLocation`, `s3:ListBucket`.

### Install (recommended local venv on WSL)
```bash
cd problem3
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # installs boto3
```

### Run
```bash
# JSON (default) to stdout
python aws_inspector.py --region us-east-1 --format json

# Table to stdout
python aws_inspector.py --region us-east-1 --format table

# Write JSON to a file
python aws_inspector.py --region us-east-1 --format json --output out.json
```

### Testing
```bash
cd problem3
chmod +x test.sh
./test.sh
```
---

## Assumptions (General)
- Shell scripts are executable (`chmod +x *.sh`).
- If `--region` is omitted, boto3 uses the AWS CLI default region.
- Only standard Python + `boto3` are used for AWS interactions.
