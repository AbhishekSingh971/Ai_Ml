from sklearn.linear_model import LogisticRegression
import numpy as np

x = np.array([[1],[2],[3],[4],[5]])
y = np.array([1,0,0,1,0])

lr = LogisticRegression()
lr.fit(x,y)

predict = lr.predict([[6]])

print("prediction for 6 hours study", predict)