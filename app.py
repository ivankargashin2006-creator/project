import streamlit as st

# Конфигурация приложения
st.set_page_config(page_title="Workers Compensation ML", layout="wide")

# Навигация по страницам проекта (Задание со слайда 13)
pages = {
    "Аналитическая панель": st.Page("analysis_and_model.py", title="Анализ и модель", icon="📊"),
    "Интерактивная презентация": st.Page("presentation.py", title="Презентация проекта", icon="👨‍💻")
}

current_page = st.navigation(pages, position="sidebar", expanded=True)
current_page.run()
