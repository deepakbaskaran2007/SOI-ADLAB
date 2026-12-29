from sklearn.linear_model import LogisticRegression

x = [[1, 5], [2, 4], [3, 4], [4, 3], [12, 1], [24, 0], [36, 1], [48, 0]]   # [months as customer, support calls]
y = [1, 1, 1, 1, 0, 0, 0, 0]                                              # 0 = Stay, 1 = Leave

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

prediction = model.predict([[2, 3]])
probability = model.predict_proba([[2, 3]])

print("Predicted Result:", "Leave" if prediction[0] == 1 else "Stay")
print("Probability of Leaving:", round(probability[0][1], 3))