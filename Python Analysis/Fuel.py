import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option('display.max_columns', None)

# Create output folder for charts
os.makedirs('images', exist_ok=True)

def save_plot(fig, filename):
    fig.savefig(os.path.join('images', filename), bbox_inches='tight', dpi=150)

# Load datasets
cars = pd.read_csv("Cars_India.csv")
petrol = pd.read_csv("petrol.csv")
diesel = pd.read_csv("diesel.csv")

cars.head()
petrol.head()
diesel.head()

print("Cars Dataset Shape:", cars.shape)
print("Petrol Dataset Shape:", petrol.shape)
print("Diesel Dataset Shape:", diesel.shape)

#check columns
print("Cars Dataset Columns:", cars.columns)
print("Petrol Dataset Columns:", petrol.columns)
print("Diesel Dataset Columns:", diesel.columns)

#Basic info about datasets
cars.info()
petrol.info()
diesel.info()

#Checking for missing values before cleaning
print("Missing values in Cars Dataset:\n", cars.isnull().sum())

#clean cars dataset
cars_clean = cars.copy()

# Remove duplicates
cars_clean.drop_duplicates(inplace=True)

# Fill missing numeric values with median
numeric_cols = [
    'Displacement',
    'No_of_Cylinders',
    'Turning Radius',
    'Fuel Tank Capacity',
    'Boot Space',
    'Fuel Efficiency'
]

for col in numeric_cols:
    cars_clean[col] = cars_clean[col].fillna(cars_clean[col].median())

# Fill missing categorical values with mode
categorical_cols = ['Transmission', 'Emission Type']

for col in categorical_cols:
    cars_clean[col] = cars_clean[col].fillna(cars_clean[col].mode()[0])

# Check for missing values after cleaning
print("Missing values in cleaned Cars Dataset:\n", cars_clean.isnull().sum())

# Check for missing values in petrol and diesel datasets 
print("Missing values in Petrol Dataset:\n", petrol.isnull().sum())
print("Missing values in Diesel Dataset:\n", diesel.isnull().sum())

#check for duplicates
print("Duplicate rows in cars:", cars.duplicated().sum())

#convert date columns to datetime format
petrol['date'] = pd.to_datetime(petrol['date'])
diesel['date'] = pd.to_datetime(diesel['date'])

print("Petrol date range:", petrol['date'].min(), "to", petrol['date'].max())
print("Diesel date range:", diesel['date'].min(), "to", diesel['date'].max())

#car makers providing best fuel efficiency
fuel_efficiency_by_maker = cars_clean.groupby('Maker')['Fuel Efficiency'].mean().sort_values(ascending=False)
print("Average Fuel Efficiency by Car Maker:\n", fuel_efficiency_by_maker)

#Most efficient fuel type
fuel_efficiency_by_fuel_type = cars_clean.groupby('Fuel')['Fuel Efficiency'].mean().sort_values(ascending=False)
print("Average Fuel Efficiency by Fuel Type:\n", fuel_efficiency_by_fuel_type)

#Effect of engine displacement on mileage
fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(data=cars_clean, x='Displacement', y='Fuel Efficiency', hue='Fuel', ax=ax)
ax.set_title('Engine Displacement vs Fuel Efficiency')
ax.set_xlabel('Engine Displacement (cc)')
ax.set_ylabel('Fuel Efficiency (km/l)')
ax.legend(title='Fuel Type')
save_plot(fig, 'displacement_vs_efficiency.png')
plt.show()

#petrol vs diesel vs hybrid fuel efficiency comparison
fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(data=cars_clean, x='Fuel', y='Fuel Efficiency', ax=ax)
ax.set_title('Fuel Efficiency Comparison by Fuel Type')
ax.set_xlabel('Fuel Type')
ax.set_ylabel('Fuel Efficiency (km/l)')
save_plot(fig, 'fuel_efficiency_comparison.png')
plt.show()

#Fuel price analysis which states has the highest fuel prices
avg_petrol_price_by_state = petrol.groupby('state')['rate'].mean().sort_values(ascending=False)
avg_diesel_price_by_state = diesel.groupby('state')['rate'].mean().sort_values(ascending=False)
print("Average Petrol Price by State:\n", avg_petrol_price_by_state)
print("Average Diesel Price by State:\n", avg_diesel_price_by_state)

#Fuel price trends over years
petrol_trends = petrol.groupby('date')['rate'].mean()
diesel_trends = diesel.groupby('date')['rate'].mean()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(petrol_trends.index, petrol_trends.values, label='Petrol')
ax.plot(diesel_trends.index, diesel_trends.values, label='Diesel')
ax.set_title('Fuel Price Trends Over Time')
ax.set_xlabel('Date')
ax.set_ylabel('Average Price (INR)')
ax.legend()
save_plot(fig, 'fuel_price_trends.png')
plt.show()

#petrol vs diesel price comparison on the basis of 5 states with highest petrol prices excluding delhi
top_petrol_states = avg_petrol_price_by_state.head(5).index
top_diesel_states = avg_diesel_price_by_state.head(5).index
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=avg_petrol_price_by_state[top_petrol_states].index, y=avg_petrol_price_by_state[top_petrol_states].values, color='blue', label='Petrol', ax=ax)
sns.barplot(x=avg_diesel_price_by_state[top_diesel_states].index, y=avg_diesel_price_by_state[top_diesel_states].values, color='orange', label='Diesel', ax=ax)
ax.set_title('Top 5 States with Highest Petrol and Diesel Prices')
ax.set_xlabel('State')
ax.set_ylabel('Average Price (INR)')
ax.legend()
save_plot(fig, 'top_states_price_comparison.png')
plt.show()

#Car providing best fuel Efficiency
best_fuel_efficiency_car = cars_clean.loc[cars_clean['Fuel Efficiency'].idxmax()]
print("Car with Best Fuel Efficiency:\n", best_fuel_efficiency_car)

#correlation between numeric features   
fig, ax = plt.subplots(figsize=(12,8))
numeric_data = cars_clean.select_dtypes(include=np.number)
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax
)
ax.set_title("Correlation Heatmap")
save_plot(fig, 'correlation_heatmap.png')
plt.show()

# Top 8 cars by fuel efficiency
top_8_fuel_efficient_cars = cars_clean.sort_values(by='Fuel Efficiency', ascending=False).head(8)
print("Top 8 Cars by Fuel Efficiency:\n", top_8_fuel_efficient_cars[['Maker', 'Model', 'Fuel Efficiency']])