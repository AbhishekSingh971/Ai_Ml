from sklearn.tree import DecisionTreeClassifier
import numpy as np

x = [[0,0],[1,1],[0,1],[1,0]]
y = [0,1,1,0]

dt = DecisionTreeClassifier()
dt.fit(x,y)

decision = dt.predict([[1,1]])

print("prediction of decision:", decision)