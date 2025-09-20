from sklearn.linear_model import LinearRegression
import numpy as np;

import matplotlib.pyplot as plt;

x = np.array([[1],[2],[3],[4],[5]]) #for study hour
y = np.array([[2],[4],[6],[8],[10]])# toppics

# to train the model
lr = LinearRegression()
lr.fit(x,y)

#predict
prediction = lr.predict([[6]])
print("Prediction for x = 6", prediction)

#plot
plt.scatter(x,y,color="blue")
plt.plot(x, lr.predict(x), color="red")
plt.show()