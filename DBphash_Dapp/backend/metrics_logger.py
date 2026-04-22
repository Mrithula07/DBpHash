import csv
import os

FILE_NAME = "blockchain_metrics.csv"

def log_metrics(operation, gas_used, latency, block_number):

    file_exists = os.path.isfile(FILE_NAME)

    with open(FILE_NAME, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Operation", "GasUsed", "LatencySeconds", "BlockNumber"])

        writer.writerow([operation, gas_used, latency, block_number])
