import json
import unittest
from pathlib import Path
import sys
import os

# Add the FARS directory to sys.path to import fars_local_v2
current_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(current_dir))
parent_dir = current_dir.parent.resolve()
sys.path.insert(0, str(parent_dir))
sys.path.insert(0, str(parent_dir / "script"))
sys.path.insert(0, str(parent_dir / "script" / "GNN"))

from fars_local_v2 import _save_report_html

class TestSaveReportHtml(unittest.TestCase):
    def test_save_report_html_with_bulletin_logs(self):
        # Path to the logs
        logs_dir = parent_dir / "FARS_Bulletin" / "logs" / "run_0"
        report_json_path = logs_dir / "report.json"
        fars_json_path = logs_dir / "fars.json"
        
        # Load the logs
        with open(report_json_path, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        with open(fars_json_path, 'r', encoding='utf-8') as f:
            fars_data = json.load(f)
            
        # Extract data for a specific key
        log_key = "departement=1|horizon=0.0"
        report_parsed = report_data[log_key]
        fars_output_dict = fars_data[log_key]
        
        # Define output directory for the test
        test_output_dir = current_dir / "test_output"
        date = "2023-06-27"
        departement = "01"
        
        # Call the function
        _save_report_html(
            report_parsed=report_parsed,
            fars_output_dict=fars_output_dict,
            log_dir=test_output_dir,
            date=date,
            departement=departement
        )
        
        # Check if the file was created
        expected_html_path = test_output_dir / f"report_{date}.html"
        self.assertTrue(expected_html_path.exists(), f"HTML report was not created at {expected_html_path}")
        
        # Check if the file is not empty
        self.assertGreater(expected_html_path.stat().st_size, 0, "HTML report is empty")
        
        print(f"Success: HTML report generated at {expected_html_path}")

if __name__ == "__main__":
    unittest.main()
