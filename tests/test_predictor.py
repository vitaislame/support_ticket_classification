from src.predictors.tfidf_predictor import classify_ticket

result = classify_ticket(
    "Не могу войти в свой аккаунт"
)

print(result)
