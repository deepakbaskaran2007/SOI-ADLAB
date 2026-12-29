from sklearn.linear_model import LogisticRegression

x = [[0, 0], [1, 0], [0, 1], [2, 0], [5, 3], [4, 2], [6, 4], [7, 5]]   # [suspicious words, links]
y = [0, 0, 0, 0, 1, 1, 1, 1]                                           # 0 = Not Spam, 1 = Spam

model = LogisticRegression()

model.fit(x, y)

m = model.coef_[0]
c = model.intercept_[0]

print("Slope:", m)
print("Intercept:", c)

prediction = model.predict([[4, 3]])
probability = model.predict_proba([[4, 3]])

print("Predicted Result:", "Spam" if prediction[0] == 1 else "Not Spam")
print("Probability of Spam:", round(probability[0][1], 3))