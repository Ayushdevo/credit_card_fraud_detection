import tempfile
import unittest
from pathlib import Path
import pandas as pd
from fraud_data import read_fraud_data

class FraudDataContractTests(unittest.TestCase):
    def test_invalid_labels_missing_columns_and_nonfinite_values_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"fraud.csv"
            frame = pd.DataFrame({"Time":[0,1], "Amount":[10,20], "Class":[0,1],
                                  **{f"V{i}":[0.1,0.2] for i in range(1,29)}})
            frame.to_csv(path,index=False)
            pd.testing.assert_frame_equal(read_fraud_data(path), frame)
            for broken in (frame.drop(columns="V1"), frame.assign(Class=[0,2]),
                           frame.assign(Amount=[-1,20]), frame.assign(V2=[0,float("inf")])):
                broken.to_csv(path,index=False)
                with self.assertRaises(ValueError):
                    read_fraud_data(path)
            path.write_text("Time,Time,Amount,Class\n0,0,1,0\n")
            with self.assertRaises(ValueError):
                read_fraud_data(path)
