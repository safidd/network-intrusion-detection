# Network Intrusion Detection (NSL-KDD)

A multi-class machine learning classifier that detects and categorizes network attacks using the NSL-KDD dataset, achieving 96% macro F1-score across 5 attack categories.

## Overview

Unlike binary phishing detection, this project tackles **multi-class classification** — distinguishing between different *types* of network attacks, similar to how a SOC analyst triages incidents by severity and category.

## Dataset

- **Source:** NSL-KDD (improved version of KDD Cup 99)
- **Size:** 125,973 connection records, 41 features
- **Categories:** normal, dos, probe, r2l, u2r

| Category | Description | Examples |
|---|---|---|
| Normal | Legitimate traffic | - |
| DoS | Denial of Service - flooding to disrupt service | neptune, smurf, teardrop |
| Probe | Network scanning/reconnaissance | satan, ipsweep, portsweep |
| R2L | Remote to Local - unauthorized remote access | guess_passwd, ftp_write |
| U2R | User to Root - privilege escalation | buffer_overflow, rootkit |

## Model

- **Algorithm:** Random Forest (100 estimators)
- **Approach:** 23 specific attack labels grouped into 5 broad categories
- **Train/Test Split:** 80% / 20% (stratified)

## Results

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| DoS | 1.00 | 1.00 | 1.00 | 9186 |
| Normal | 1.00 | 1.00 | 1.00 | 13469 |
| Probe | 1.00 | 0.99 | 1.00 | 2331 |
| R2L | 0.99 | 0.97 | 0.98 | 199 |
| U2R | 0.89 | 0.80 | 0.84 | 10 |

**Macro F1: 0.96** | **Weighted F1: 1.00**

## Key Findings

- The model performs near-perfectly on high-volume attacks (DoS, Probe)
- Rare attack types (R2L, U2R) are harder to detect due to limited training examples
- Almost all misclassifications follow the pattern "attack classified as normal" — never the reverse, suggesting these stealthy attacks are designed to blend in with legitimate traffic
- Most important features: src_bytes, same_srv_rate, dst_bytes, flag, error rate features

## Real-World Relevance

- Demonstrates multi-class threat categorization, used in SIEM and IDS systems
- Shows the real challenge in intrusion detection: rare, low-volume attacks (R2L/U2R) that mimic normal traffic are the hardest to catch — and the most dangerous

## How to Run

pip install pandas scikit-learn matplotlib seaborn
python3 train_model.py

## Skills Demonstrated

Python, Scikit-learn, Random Forest, Multi-class Classification, Network Security, Feature Engineering
