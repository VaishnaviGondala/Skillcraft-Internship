# Task 01 - Linear Regression for House Price Prediction
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


# Step 1: Load dataset
data = pd.read_csv("train.csv")
print("Dataset loaded successfully")
print(data.head())

# Step 2: Select features and target
X = data[["GrLivArea", "BedroomAbvGr", "FullBath"]]  # square footage, bedrooms, bathrooms
y = data["SalePrice"]

# Step 3: Split into train & test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Evaluate model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Save metrics and prediction to a file
with open("model_output.txt", "w") as f:
    f.write("Model Evaluation:\n")
    f.write(f"Mean Squared Error: {mse:.4f}\n")
    f.write(f"R² Score: {r2:.4f}\n")



# Step 6: Predict a new house price
new_house = [[2000, 3, 2]]  # 2000 sqft, 3 bedrooms, 2 bathrooms
predicted_price = model.predict(new_house)
predicted_price = model.predict(new_house)

# Save prediction to the same file
with open("model_output.txt", "a") as f:
    f.write("\nPredicted Price for new house:\n")
    f.write(f"{predicted_price[0]:.2f}\n")


# Step 7 (Optional): Plot actual vs predicted prices
plt.scatter(y_test, y_pred, color="blue", alpha=0.5)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.savefig("Prediction_graph.png")
plt.show()

