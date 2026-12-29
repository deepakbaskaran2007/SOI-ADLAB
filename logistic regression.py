from sklearn.linear_model import LogisticRegression

x = [[1], [2], [3], [4], [5], [6], [7], [8]]   # Study hours
y = [0, 0, 0, 0, 1, 1, 1, 1]                   # 0 = Fail, 1 = Pass

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0][0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

prediction = model.predict([[4.5]])
probability = model.predict_proba([[4.5]])

print("Predicted Result:", "Pass" if prediction[0] == 1 else "Fail")
print("Probability of Pass:", round(probability[0][1], 3))