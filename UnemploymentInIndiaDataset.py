import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("E:/Unemployment in India.csv")
df.columns = df.columns.str.strip()
df = df.dropna()
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

plt.figure(figsize=(12,6))
sns.lineplot(x="Date", y="Estimated Unemployment Rate (%)", data=df, hue="Area")
plt.title("Unemployment Rate Over Time (Rural vs Urban)")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend(title="Area")
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x="Area", y="Estimated Unemployment Rate (%)", data=df, estimator="mean", ci=None)
plt.title("Average Unemployment Rate: Rural vs Urban")
plt.ylabel("Unemployment Rate (%)")
plt.show()

plt.figure(figsize=(12,6))
state_avg = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False)
sns.barplot(x=state_avg.values, y=state_avg.index, palette="viridis")
plt.title("Average State-wise Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("State/Region")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(df[["Estimated Unemployment Rate (%)","Estimated Employed","Estimated Labour Participation Rate (%)"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
