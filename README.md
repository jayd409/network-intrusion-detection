# Network Intrusion Detection System

Analyzes 80,000+ network traffic records to detect and classify cyberattacks using a custom Random Forest classifier built from scratch with NumPy — achieving 90% accuracy across 4 attack categories.

## Business Question
Can a machine learning model reliably distinguish normal network traffic from malicious activity, and which traffic features are most predictive of attacks?

## Key Findings
- 80,000+ records classified across 5 categories: Normal, DoS, Probe, R2L, U2R
- Custom Random Forest (50 decision stumps, bootstrap sampling) achieves ~90% accuracy and 0.85+ F1 score
- Packet duration, byte ratio, and connection count are top 3 predictive features for attack detection
- False positive rate held to ~5%, balancing security sensitivity with operational noise tolerance

## How to Run
```bash
pip install -r requirements.txt
python3 main.py
```
Open `outputs/intrusion_dashboard.html` in your browser.

## Project Structure
- **src/data.py** - Loads network traffic records and generates synthetic fallback data
- **src/features.py** - Z-score normalization, categorical encoding, and feature engineering
- **src/random_forest.py** - Custom Random Forest classifier built from scratch using NumPy
- **src/analysis.py** - Accuracy, precision, recall, F1 evaluation and confusion matrix
- **src/utils.py** - Dashboard HTML export

## Tech Stack
Python, NumPy, Pandas, Matplotlib, Seaborn

## Author
Jay Desai · [jayd409@gmail.com](mailto:jayd409@gmail.com) · [Portfolio](https://jayd409.github.io)
