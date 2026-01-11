# Ops-Oracle
Ops Oracle: An AI-powered CI/CD failure detector featuring a two-stage architecture. It combines a custom local Transformer model for fast error detection with an external LLM (Claude/GPT/Gemini) + RAG pipeline for deep root cause analysis and automated remediation.

# 🔮 LogSage: AI-Powered CI/CD Failure Analysis

**LogSage** is an intelligent log analysis tool designed to autonomously detect, diagnose, and remediate CI/CD pipeline failures. It utilizes a novel **Two-Stage Architecture** that balances speed, cost, and accuracy by combining a custom local Transformer with powerful external LLMs and Retrieval-Augmented Generation (RAG).

## 🚀 Key Features

* **⚡ Stage 1: Local LLM (Speed & Privacy)**
    * Runs a custom-built Transformer model locally to scan logs for error lines, types, and severity.
    * Uses **Focal Loss** training to handle class imbalance in error detection.
    * Extremely fast pre-filtering without API costs.

* **🧠 Stage 2: Verification & Deep Analysis**
    * Engages external LLMs (Claude, Gemini, OpenAI) only when the local model has low confidence or the error is novel.
    * Validates Stage 1 findings to prevent hallucinations.

* **📚 Self-Learning RAG Engine**
    * Maintains a **Solution Knowledge Base** using FAISS vector search.
    * Automatically learns from past successful fixes. If an error pattern reoccurs, LogSage suggests the proven solution immediately without querying external APIs.

* **🛠️ Automated Remediation**
    * Suggests and can execute specific commands to fix issues (e.g., `npm install`, `docker prune`, `pytest --clear-cache`).
    * Includes a tool registry for package management, git operations, and system fixes.

* **🧪 Synthetic Data Generation**
    * Includes a dataset builder that generates synthetic error logs (PyTest failures, Docker crashes, NPM errors) to bootstrap training.

## 🏗️ Architecture

LogSage operates on a "Escalation of Force" principle:

1.  **Ingestion:** The `LogTokenizer` processes raw log files, preserving line information.
2.  **Detection (Stage 1):** The `LogErrorDetectorLLM` (Custom PyTorch Transformer) scans for anomalies.
3.  **Retrieval:** The system queries the local RAG Knowledge Base. If a matching solution exists (high confidence), it is returned immediately.
4.  **Escalation (Stage 2):** If the error is new or complex, the context is sent to an external LLM for "Root Cause Analysis".
5.  **Learning:** The new solution is embedded and saved to the Knowledge Base for future use.

## 📦 Installation

```bash
# Clone the repository
git clone [https://github.com/Bunny-code28/Ops-Oracle.git](https://github.com/Bunny-code28/Ops-Oracle.git)
cd logsage

# Install dependencies
pip install -r requirements.txt

# Setup API keys (Optional, for Stage 2)
python main.py setup
