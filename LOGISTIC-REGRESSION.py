import numpy as np
from sklearn.linear_model import LogisticRegression

# study hours
X = np.array([[1],[2],[3],[4],[5]])

# pass/fail
y = np.array([0,0,0,1,1])

model = LogisticRegression()

model.fit(X,y)

result = model.predict([[3]])

print("Prediction (0=Fail,1=Pass):", result)