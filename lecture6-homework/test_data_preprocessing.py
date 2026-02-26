# Import packages and functions
import pandas as pd

# Load the healthy_lifestyle dataset
rankings = pd.read_csv("healthy_lifestyle.csv")

# Drop features annual_hours_worked and cost_bottled_water
#rankings.drop(axis=1, labels=["annual_hours_worked", "cost_bottled_water"], inplace=True)

# Print summary of rankings dataframe
print(rankings.info())

# Count duplicate values in the feature happiness_levels
count = rankings.duplicated(subset=["happiness_levels"]).sum() 

# Print the count
print(count)
print(rankings)
# Drop missing values in the instance 9
rankings_clean = rankings.dropna()
print(rankings_clean)
# Print summary of rankings dataframe
print(rankings.info())