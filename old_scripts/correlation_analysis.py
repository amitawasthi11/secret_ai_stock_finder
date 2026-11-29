
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the returns we calculated earlier
returns = pd.read_csv(
    "stock_returns.csv",
    index_col=0,
    parse_dates=True
)

# 2. Calculate the correlation matrix
correlation = returns.corr()

# 3. Print the results
print("Correlation Matrix:")
print(correlation.round(2))

# 4. Save the matrix
correlation.to_csv("correlation_matrix.csv")

# 5. Visualize the correlations
fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(correlation.columns)))
ax.set_yticks(range(len(correlation.index)))

ax.set_xticklabels(correlation.columns)
ax.set_yticklabels(correlation.index)

fig.colorbar(image, ax=ax, label="Correlation")

plt.title("Stock Return Correlation Matrix")
plt.tight_layout()
plt.show()
