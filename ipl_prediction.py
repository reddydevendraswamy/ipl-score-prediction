import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset (you can expand later)
data = {
    'runs': [50, 80, 120, 150, 100, 60, 90],
    'wickets': [1, 2, 3, 4, 2, 1, 3],
    'overs': [6, 10, 15, 18, 12, 8, 14],
    'final_score': [180, 200, 220, 250, 210, 190, 230]
}

df = pd.DataFrame(data)

# Features and target
X = df[['runs', 'wickets', 'overs']]
y = df['final_score']

# Train model
model = LinearRegression()
model.fit(X, y)

# Test prediction
runs = int(input("Enter current runs: "))
wickets = int(input("Enter wickets: "))
overs = int(input("Enter overs: "))

prediction = model.predict([[runs, wickets, overs]])

print("Predicted Final Score:", int(prediction[0]))