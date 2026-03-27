import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Algerian_forest_fires_cleaned_dataset.csv')
df.head()

df.drop(['day','month','year'], axis=1, inplace=True)

df['Classes'].value_counts()

## Encoding
df['Classes'] = np.where(df['Classes'].str.contains("not fire"), 0, 1)
df['Classes'].value_counts()

## Independent And dependent features
X = df.drop('FWI', axis=1)
y = df['FWI']

# Train Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

## Check for multicollinearity
plt.figure(figsize=(12,10))
corr = X_train.corr()
sns.heatmap(corr, annot=True)
plt.show()   

def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold: 
                colname = corr_matrix.columns[i]
                col_corr.add(colname)
    return col_corr

corr_features = correlation(X_train, 0.85)

## drop features when correlation is more than 0.85 
X_train.drop(corr_features, axis=1, inplace=True)
X_test.drop(corr_features, axis=1, inplace=True)

X_train.shape, X_test.shape

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

plt.subplots(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.boxplot(data=X_train)
plt.title('X_train Before Scaling')

plt.subplot(1, 2, 2)
sns.boxplot(data=X_train_scaled)
plt.title('X_train After Scaling')

plt.show()   

# Linear Regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

linreg = LinearRegression()
linreg.fit(X_train_scaled, y_train)

y_pred = linreg.predict(X_test_scaled)

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.title("Linear Regression")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()   

# Lasso
from sklearn.linear_model import Lasso

lasso = Lasso()
lasso.fit(X_train_scaled, y_train)

y_pred = lasso.predict(X_test_scaled)

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.title("Lasso Regression")
plt.show()   

# LassoCV
from sklearn.linear_model import LassoCV

lassocv = LassoCV(cv=5)
lassocv.fit(X_train_scaled, y_train)

y_pred = lassocv.predict(X_test_scaled)

plt.scatter(y_test, y_pred)
plt.title("LassoCV")
plt.show()   

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

# Ridge
from sklearn.linear_model import Ridge

ridge = Ridge()
ridge.fit(X_train_scaled, y_train)

y_pred = ridge.predict(X_test_scaled)

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.title("Ridge Regression")
plt.show()  

# RidgeCV
from sklearn.linear_model import RidgeCV

ridgecv = RidgeCV(cv=5)
ridgecv.fit(X_train_scaled, y_train)

y_pred = ridgecv.predict(X_test_scaled)

plt.scatter(y_test, y_pred)
plt.title("RidgeCV")
plt.show()   

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

# ElasticNet (kept only once)
from sklearn.linear_model import ElasticNet

elastic = ElasticNet()
elastic.fit(X_train_scaled, y_train)

y_pred = elastic.predict(X_test_scaled)

print("Mean absolute error", mean_absolute_error(y_test, y_pred))
print("R2 Score", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.title("ElasticNet")
plt.show()   