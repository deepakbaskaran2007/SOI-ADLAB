from sklearn.linear_model import LogisticRegression

x = [[1, 1], [2, 1], [1.5, 2], [3, 1], [20, 6], [25, 8], [30, 5], [18, 7]]   # [amount (thousands), transactions last hour]
y = [0, 0, 0, 0, 1, 1, 1, 1]                                                 # 0 = Genuine, 1 = Fraud

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

prediction = model.predict([[22, 6]])
probability = model.predict_proba([[22, 6]])

print("Predicted Result:", "Fraud" if prediction[0] == 1 else "Genuine")
print("Probability of Fraud:", round(probability[0][1], 3))