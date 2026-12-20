"""Run the whole Python test suite and save a summary to reports/test_results.json
(shown on the Project Details page).

    .venv\\Scripts\\python.exe tests\\run_all.py
"""
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
xml_path = ROOT / "reports" / "pytest_results.xml"
xml_path.parent.mkdir(exist_ok=True)
code = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:warnings", f"--junitxml={xml_path}"], cwd=ROOT)
suite = ET.parse(xml_path).getroot()
suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
total, failures, errors, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
failed = [f"{c.get('classname')}::{c.get('name')}" for c in suite.iter("testcase")
          if c.find("failure") is not None or c.find("error") is not None]
summary = {"created": datetime.now().isoformat(timespec="seconds"), "total": total,
           "passed": total - failures - errors - skipped, "failed": failures + errors, "skipped": skipped,
           "failed_tests": failed, "suite": "Python (pytest)", "platform": sys.platform,
           "note": "Automated tests; camera and speaker hardware must be verified manually (see README checklist)."}
(ROOT / "reports" / "test_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
sys.exit(code)
