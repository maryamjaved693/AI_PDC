"""Turn a saved Serial Monitor log into a CSV for `train_model.py --raw`.

Usage:  python log_to_csv.py serial.txt > real_log.csv
Keeps only the lines the firmware prints as  DATA,<seconds>,<0|1>
"""
import sys

print("timestamp_s,occupied")
for line in open(sys.argv[1], encoding="utf-8", errors="ignore"):
    if "DATA," in line:
        print(line[line.index("DATA,") + 5:].strip())
