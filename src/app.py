import streamlit as st
import sys
from pathlib import Path

# Чтобы Streamlit видел наши модули при запуске из корня
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.predictors.tfidf_predictor import classify_ticket as classify_tfidf
from src.predictors.rubert_predictor import classify_ticket as classify_rubert

# Настройка страницы
st.set_page_config(page_title="Классификатор обращений", page_icon="🎫", layout="centered")

st.title(" Классификация обращений в поддержку")
st.markdown("Введите текст обращения, чтобы определить его тему и необходимость ручной проверки.")

# Выбор модели (чтобы показать преподавателю, что вы умеете работать и с baseline, и с нейросетью)
model_choice = st.radio(
    "Выберите модель для предсказания:",
    ("RuBERT (нейросеть)", "TF-IDF + LogReg (baseline)"),
    horizontal=True
)

# Поле ввода
text_input = st.text_area("Текст обращения:", height=150, placeholder="Например: Не могу войти в свой аккаунт...")

if st.button("Классифицировать", type="primary"):
    if not text_input.strip():
        st.warning("Пожалуйста, введите текст обращения.")
    else:
        with st.spinner("Модель думает..."):
            try:
                # Вызываем нужный предиктор в зависимости от выбора
                if model_choice.startswith("RuBERT"):
                    result = classify_rubert(text_input)
                else:
                    result = classify_tfidf(text_input)
                
                st.success("Обращение обработано!")
                
                # Красиво отображаем результат
                st.markdown(f"### Тема обращения: **{result['topic_id']} — {result['category']}**")
                st.markdown(f"**Уверенность модели:** `{result['confidence']:.2%}`")

                # Слайдер для настройки порога
                custom_threshold = st.slider("Порог уверенности для ручной проверки", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
                
                # Переопределяем решение на основе нового порога
                is_needs_human = result['confidence'] < custom_threshold

                # Показываем решение: авто или ручная проверка
                if is_needs_human:
                    st.error(f" **Решение:** Отправить на ручную классификацию.\n\nУверенность ({result['confidence']:.2%}) ниже установленного порога ({custom_threshold:.2f}).")
                else:
                    st.info(f" **Решение:** Автоматическая маршрутизация.\n\nУверенность ({result['confidence']:.2%}) выше установленного порога ({custom_threshold:.2f}).")
                
                # Показываем решение: авто или ручная проверка
                if result['needs_human']:
                    st.error(f" **Решение:** Отправить на ручную классификацию.\n\nУверенность ниже порога ({result['threshold']:.2f}).")
                else:
                    st.info(f" **Решение:** Автоматическая маршрутизация.\n\nУверенность выше порога ({result['threshold']:.2f}).")
                    
            except FileNotFoundError as e:
                st.error(f"Ошибка: Не найдены файлы модели. Убедитесь, что папки `models/rubert` и `models/tfidf_logreg` существуют. Детали: {e}")
            except Exception as e:
                st.error(f"Произошла ошибка при предсказании: {e}")

# Боковая панель с информацией
with st.sidebar:
    st.header("О проекте")
    st.write("Учебный проект по курсу Нейронные сети.")
    st.write("Датасет: синтетические обращения на русском языке (9 классов).")
    st.write("Модели: RuBERT (fine-tuned) и Baseline (TF-IDF + LogisticRegression).")
