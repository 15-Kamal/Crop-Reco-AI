"""Print the synthetic-data test report in the terminal.   python -m scripts.run_tests_report"""
from app.config import get_settings
from app.services.registry import ModelRegistry
from app.services.testing import full_report

if __name__ == "__main__":
    rep = full_report(ModelRegistry(get_settings()).load())
    for c in rep["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']:<58} {c['value']:<8} ({c['threshold']})")
    print("\nOVERALL:", "PASS" if rep["passed"] else "FAIL")
    raise SystemExit(0 if rep["passed"] else 1)
