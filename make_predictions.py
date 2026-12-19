import os
import pickle
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, "src")
import train as tr

from secretkeys import ACCESS_KEY, KEY_ID

os.environ["AWS_ACCESS_KEY_ID"] = KEY_ID
os.environ["AWS_SECRET_ACCESS_KEY"] = ACCESS_KEY

df = tr.read_s3_csv("mlops26-course-bucket", "prepared/listings.csv")
X = df[tr.NUM_FEATURES + tr.CAT_FEATURES]
y = df[tr.TARGET]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with open("model.pkl", "rb") as f:
    pipeline = pickle.load(f)

test = df.loc[X_test.index].copy()
test["prediction"] = pipeline.predict(X_test).round(2)

cols = ["listing_id", "accommodates", "room_type",
        "neighbourhood_cleansed", "price", "prediction"]

base = test.sample(n=1000, random_state=1)
new = test[test["accommodates"] >= 4].sample(n=600, random_state=1)

base[cols].to_csv("data_samples/predictions_base.csv", index=False)
new[cols].to_csv("data_samples/predictions_new.csv", index=False)
print(len(base), len(new))
