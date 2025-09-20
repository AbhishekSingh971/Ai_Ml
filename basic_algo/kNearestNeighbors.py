from sklearn.neighbors import KNeighborsClassifier
import numpy as np

x = [[1,2],[2,3],[3,4],[6,7],[7,8],[8,9]]
y = ['A', "B", "C","F", "G", "H"]

knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(x,y)

classify = knn.predict([[5,6]])

print("classify throgh knn for [5,6]:",classify)