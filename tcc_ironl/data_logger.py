"""CSV log of each interaction, in the format used for the HRI '24 evaluation.

Columns map to the paper's notation: input command c_n, receive time t_n^r, response time t_n^s, true action sequence a_n, predicted sequence â_n and execution success s_n.
"""

import csv
import os
from datetime import datetime


class LogEntry:
    def __init__(self):
        self.timestamp = datetime.now().isoformat()
        self.input_command = ''  # c_n
        self.input_timestamp = ''  # t_n^r
        self.response_timestamp = ''  # t_n^s
        self.true_action_sequence = ''  # a_n
        self.predicted_action_sequence = ''  # \hat{a}_n
        self.execution_success = ''  # s_n


HEADER = [
    'Timestamp',
    'Input Command',
    'Input Timestamp',
    'Response Timestamp',
    'True Action Sequence',
    'Predicted Action Sequence',
    'Execution Success',
]


class DataLogger:
    def __init__(self, log_file='robot_log.csv'):
        self.log_file = os.path.expanduser(log_file)
        file_exists = os.path.isfile(self.log_file)
        self.file = open(self.log_file, 'a', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.file)
        if not file_exists:
            self.csv_writer.writerow(HEADER)
            self.file.flush()

    def log_entry(self, log_entry):
        self.csv_writer.writerow([
            log_entry.timestamp,
            log_entry.input_command,
            log_entry.input_timestamp,
            log_entry.response_timestamp,
            log_entry.true_action_sequence,
            log_entry.predicted_action_sequence,
            log_entry.execution_success,
        ])
        self.file.flush()

    def close(self):
        self.file.close()
