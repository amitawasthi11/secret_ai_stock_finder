
# # Stock prices for five days
# prices = [100, 105, 102, 108, 110]

# # Calculate daily percentage returns
# for i in range(1, len(prices)):
#     previous_price = prices[i - 1]
#     current_price = prices[i]

#     daily_return = (
#         (current_price - previous_price)
#         / previous_price
#     ) * 100

#     print(f"Day {i + 1}: {daily_return:.2f}%")

import pandas as pd

data = {
    "NVDA": [100, 105, 102, 108],
    "MSFT": [400, 408, 405, 412],
    "GOOGL": [170, 175, 173, 178]
}

df = pd.DataFrame(data)

print(df)
