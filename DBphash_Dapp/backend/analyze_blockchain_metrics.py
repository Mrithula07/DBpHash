import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("blockchain_metrics.csv")

print("\n=== Gas Statistics ===")
print(df.groupby("Operation")["GasUsed"].describe())

print("\n=== Latency Statistics ===")
print(df.groupby("Operation")["LatencySeconds"].describe())

# Gas Bar Plot
plt.figure()
df.groupby("Operation")["GasUsed"].mean().plot(kind="bar")
plt.ylabel("Average Gas Used")
plt.title("Average Gas Consumption per Operation")
plt.tight_layout()
plt.savefig("gas_analysis.pdf")
plt.close()

# Latency Plot
plt.figure()
df.groupby("Operation")["LatencySeconds"].mean().plot(kind="bar")
plt.ylabel("Average Latency (seconds)")
plt.title("Transaction Confirmation Latency")
plt.tight_layout()
plt.savefig("latency_analysis.pdf")
plt.close()

print("Analysis complete.")
