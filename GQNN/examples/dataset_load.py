"""Read, encode, scale and split the bundled Employee_Salary_Dataset.csv."""

import os

import numpy as np

from GQNN.data.dataset import Data_Read
from GQNN.models.data_split import DataSplitter

data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Employee_Salary_Dataset.csv")

df = Data_Read.Read_csv(data_path)                  # read + remove duplicates + fill gaps
df = Data_Read.convert_strings_to_numeric()         # Gender -> Gender_Male (0/1)
scaled_df = Data_Read.Scale_data(method="minmax")   # numeric columns -> [0, 1]

print("\nScaled DataFrame (Min-Max scaling):")
print(scaled_df.head())

x = scaled_df.drop(columns=["ID", "Gender_Male"])
y = scaled_df["Gender_Male"].astype(int)

x_train, x_test, y_train, y_test = DataSplitter(x, y, train_size=0.75, random_state=43).split()

x_train, x_test = np.array(x_train), np.array(x_test)
y_train, y_test = np.array(y_train).ravel(), np.array(y_test).ravel()

print(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
print(f"x_test shape:  {x_test.shape}, y_test shape:  {y_test.shape}")
print(f"Number of qubits needed: {x_train.shape[1]}")
