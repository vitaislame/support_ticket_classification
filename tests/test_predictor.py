import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.predictors.tfidf_predictor import (classify_ticket as classify_tfidf)
from src.predictors.rubert_predictor import (classify_ticket as classify_rubert)

# result = classify_ticket(
#     "Не могу войти в свой аккаунт"
# )
# print(result)

prompts = [
    "Мошенники!!! Украли все деньги!",
    "Не могу войти в свой аккаунт",
    "Продавец отправляет нецензурные фотографии в личные сообщения",
    "Хочу узнать возможности продвижения объявления",
    "Не приходит сообщение с кодом для регистрации",
    "Идите к черту!!! Весь день не работает ваш сайт, потерял деньги на экране оплаты",
    "Помогите пожалуйста, продавец не выполнил услугу и закрыл спор, хочу вернуть деньги",
    "Здравствуйте"
]

for i in range(len(prompts)):
    print("baseline: ", classify_tfidf(prompts[i]))
    print("ruBert: ", classify_rubert(prompts[i]))
    print("\n")
    

