"""Train the real / synthetic / hybrid models.   python -m scripts.train_all [--trees 300]"""
import argparse
import json
import logging

from app.services.training import train_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=300)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(train_all(n_estimators=a.trees), indent=2))
