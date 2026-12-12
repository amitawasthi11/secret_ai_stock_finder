import pandas as pd
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR


# Load rolling correlation data
rolling = pd.read_csv(
    RESULTS_DIR / "rolling_correlations.csv",
    index_col=0,
    parse_dates=True
)

# Remove initial incomplete windows
rolling = rolling.dropna()

# Create chart
plt.figure(figsize=(14, 7))

# Plot each stock
for ticker in rolling.columns:

    plt.plot(
        rolling.index,
        rolling[ticker],
        label=ticker,
        linewidth=2
    )

# Add zero reference line
plt.axhline(
    y=0,
    color="black",
    linestyle="--"
)

# Add chart information
plt.title(
    "30-Day Rolling Market-Adjusted AI Correlation",
    fontsize=16
)

plt.xlabel("Date")
plt.ylabel("Correlation")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

# Save chart
plt.savefig(
    RESULTS_DIR / "rolling_chart.png",
    dpi=300
)

# Display chart
plt.show()