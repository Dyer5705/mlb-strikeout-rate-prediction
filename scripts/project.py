from pathlib import Path
import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.iolib.summary2 import summary_col


# The repository folder is one level above scripts/
project_folder = Path(__file__).resolve().parent.parent
# Load data from the data folder
stats = pd.read_csv(project_folder / "data" / "stats.csv")

# Arrange each pitcher's seasons in order
stats = stats.sort_values(["player_id", "year"])

# Copy each pitcher's following row's year and K% onto the current row
stats["next_year"] = stats.groupby("player_id")["year"].shift(-1)
stats["next_k_percent"] = stats.groupby("player_id")["k_percent"].shift(-1)

# Keep rows where the following season is exactly one year later
paired_stats = stats[
    stats["next_year"] == stats["year"] + 1
].copy()

# Check the number of pairs for each starting year
print(paired_stats["year"].value_counts().sort_index())


#The Model
##Use earlier season pairs to train the models
train = paired_stats[
    paired_stats["year"].isin([2021, 2022, 2023])
].copy()

##Use 2024 stats to predict 2025 K%
test = paired_stats[
    paired_stats["year"] == 2024
].copy()

print("Training rows:", len(train))
print("Testing rows:", len(test))

##Select the predictor and the outcome
###Training the model on k_percent to predict next year k_percent
X_train = train[["k_percent"]]
y_train = train["next_k_percent"]

###Testing the model for predicting next year's k_percent
X_test = test[["k_percent"]]
y_test = test["next_k_percent"]

##Learn the regression formula from the training data
baseline = LinearRegression()
baseline.fit(X_train, y_train)

##Predict 2025 K% using 2024 K%
baseline_predictions = baseline.predict(X_test)

##Evaluate the predictions
baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_r2 = r2_score(y_test, baseline_predictions)

print(f"Intercept: {baseline.intercept_:.3f}")
print(f"K% coefficient: {baseline.coef_[0]:.3f}")
print(f"Test MAE: {baseline_mae:.3f} percentage points")
print(f"Test R²: {baseline_r2:.3f}")

#Model 2: Current K% and whiff %
#Redoing previous steps expect building model with k_percent and whiff_percent as independent variables
whiff_features = ["k_percent", "whiff_percent"]

whiff_model = LinearRegression()
whiff_model.fit(train[whiff_features], y_train)

whiff_predictions = whiff_model.predict(test[whiff_features])

whiff_mae = mean_absolute_error(y_test, whiff_predictions)
whiff_r2 = r2_score(y_test, whiff_predictions)

print("\nModel 2: K% + Whiff %")
print(f"Test MAE: {whiff_mae:.3f} percentage points")
print(f"Test R²: {whiff_r2:.3f}")


##Model 3: Current K% and swing %
swing_features = ["k_percent", "swing_percent"]

swing_model = LinearRegression()
swing_model.fit(train[swing_features], y_train)

swing_predictions = swing_model.predict(test[swing_features])

swing_mae = mean_absolute_error(y_test, swing_predictions)
swing_r2 = r2_score(y_test, swing_predictions)

print("\nModel 3: K% + Swing %")
print(f"Test MAE: {swing_mae:.3f} percentage points")
print(f"Test R²: {swing_r2:.3f}")


#Model 4: Current K%, whiff %, and swing %
full_features = ["k_percent", "whiff_percent", "swing_percent"]

full_model = LinearRegression()
full_model.fit(train[full_features], y_train)

full_predictions = full_model.predict(test[full_features])

full_mae = mean_absolute_error(y_test, full_predictions)
full_r2 = r2_score(y_test, full_predictions)

print("\nModel 4: K% + Whiff % + Swing %")
print(f"Test MAE: {full_mae:.3f} percentage points")
print(f"Test R²: {full_r2:.3f}")


#Building a Table with all the outputs, for presentation
feature_sets = [
    ["k_percent"],
    ["k_percent", "whiff_percent"],
    ["k_percent", "swing_percent"],
    ["k_percent", "whiff_percent", "swing_percent"]
]

regression_results = []

for features in feature_sets:
    # Include an intercept in each regression
    X = sm.add_constant(train[features])

    # Fit OLS with standard errors clustered by pitcher
    result = sm.OLS(train["next_k_percent"], X).fit(
        cov_type="cluster",
        cov_kwds={"groups": train["player_id"]},
        use_t=True
    )

    regression_results.append(result)

# Arrange the regressions side by side
regression_table = summary_col(
    regression_results,
    model_names=["Model 1", "Model 2", "Model 3", "Model 4"],
    stars=True,
    float_format="%.3f",
    regressor_order=[
        "k_percent",
        "whiff_percent",
        "swing_percent",
        "const"
    ],
    info_dict={"Training N": lambda result: f"{int(result.nobs):,}"}
)

print(regression_table)

# Save a table that Quarto can include
table_text = (
    "```{=html}\n"
    + regression_table.as_html()
    + "\n```\n"
)

table_path = project_folder / "regression_table.md"
table_path.write_text(table_text, encoding="utf-8")

# Testing Model 2's predictive ability vs actual K %
# Find Hunter Greene's 2024-to-2025 by player id
# Add Model 2 predictions to the test data
test["predicted_k_percent"] = whiff_predictions

# Select Hunter Greene
greene = test.loc[test["player_id"] == 668881].iloc[0]
print(greene)

# Show his inputs, prediction, and actual result
print(greene[
    ["k_percent", "whiff_percent",
     "predicted_k_percent", "next_k_percent"]
])

# Calculate his prediction error
error = abs(greene["predicted_k_percent"] - greene["next_k_percent"])
print(f"Absolute error: {error:.2f} percentage points")




