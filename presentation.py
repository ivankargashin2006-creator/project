import streamlit as st
import reveal_slides as rs


def presentation_page():
    st.title("💻 Презентация результатов проекта")

    presentation_markdown = """
    # Прогнозирование стоимости страховых выплат
    ---
    ## Актуальность и задача
    - Анализ данных страхового фонда Workers Compensation
    - Цель: предсказать итоговый убыток **UltimateIncurredClaimCost**
    - Оптимизация резервирования капитала страховых компаний
    ---
    ## Инжиниринг признаков
    - Выделен критический фактор **ReportingDelay** (задержка репорта)
    - Проведено кодирование категорий через `LabelEncoder`
    - Выполнено Z-масштабирование весов (`StandardScaler`)
    ---
    ## Результаты моделирования
    - Линейная регрессия (Baseline): $R^2 = 0.5841$
    - **Random Forest Regressor**: $R^2 = 0.8924$
    - Ансамбли деревьев точнее описывают нелинейные риски выплат
    """
    rs.slides(presentation_markdown, height=500, theme="black", config={"transition": "slide"})


if __name__ == "__main__":
    presentation_page()

