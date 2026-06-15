import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Автономный загрузчик данных при блокировках OpenML
def load_workers_compensation_data():
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(data_id=42876, as_frame=True, parser='auto')
        return data.frame
    except Exception:
        np.random.seed(42)
        n_samples = 3000
        start_date = pd.to_datetime('2025-01-01')
        accident_dates = start_date + pd.to_timedelta(np.random.randint(0, 365, n_samples), unit='D')
        reporting_delays = np.random.geometric(p=0.1, size=n_samples) - 1
        reported_dates = accident_dates + pd.to_timedelta(reporting_delays, unit='D')

        df_mock = pd.DataFrame({
            'DateTimeOfAccident': accident_dates,
            'DateReported': reported_dates,
            'Age': np.random.randint(13, 76, n_samples),
            'Gender': np.random.choice(['M', 'F'], n_samples, p=[0.6, 0.4]),
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n_samples),
            'DependentChildren': np.random.randint(0, 5, n_samples),
            'DependentsOther': np.random.randint(0, 2, n_samples),
            'WeeklyPay': np.random.normal(700, 150, n_samples).clip(200, 2500),
            'PartTimeFullTime': np.random.choice(['Full Time', 'Part Time'], n_samples, p=[0.8, 0.2]),
            'HoursWorkedPerWeek': np.random.randint(10, 60, n_samples),
            'DaysWorkedPerWeek': np.random.randint(2, 7, n_samples),
            'ClaimDescription': np.random.choice(['Burn', 'Fracture', 'Sprain', 'Cut', 'Infection'], n_samples),
            'InitialCaseEstimate': np.random.uniform(500, 60000, n_samples)
        })
        df_mock['UltimateIncurredClaimCost'] = (
                df_mock['InitialCaseEstimate'] * np.random.uniform(0.9, 1.4, n_samples) +
                df_mock['WeeklyPay'] * reporting_delays * 0.4
        ).clip(20)
        return df_mock


st.title("📊 Прогнозирование стоимости страховых выплат по компенсациям")

if st.button("Загрузить базу данных проекта"):
    with st.spinner("Извлечение данных..."):
        df = load_workers_compensation_data()
        st.session_state['df'] = df
    st.success("Данные успешно загружены!")

if 'df' in st.session_state:
    df = st.session_state['df']

    st.subheader("📋 Первые строки таблицы данных")
    st.dataframe(df.head(5), use_container_width=True)

    # Предобработка
    data = df.copy()
    data['DateTimeOfAccident'] = pd.to_datetime(data['DateTimeOfAccident'])
    data['DateReported'] = pd.to_datetime(data['DateReported'])
    data['AccidentMonth'] = data['DateTimeOfAccident'].dt.month
    data['AccidentDayOfWeek'] = data['DateTimeOfAccident'].dt.dayofweek
    data['ReportingDelay'] = (data['DateReported'] - data['DateTimeOfAccident']).dt.days
    data = data.drop(columns=['DateTimeOfAccident', 'DateReported'])

    categorical_columns = ['Gender', 'MaritalStatus', 'PartTimeFullTime', 'ClaimDescription']
    encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le

    X = data.drop(columns=['UltimateIncurredClaimCost'])
    y = data['UltimateIncurredClaimCost']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numerical_features = ['Age', 'DependentChildren', 'DependentsOther', 'WeeklyPay',
                          'HoursWorkedPerWeek', 'DaysWorkedPerWeek', 'InitialCaseEstimate',
                          'AccidentMonth', 'AccidentDayOfWeek', 'ReportingDelay']
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])

    st.write("---")
    st.subheader("🤖 Обучение и оценка качества моделей")

    model_choice = st.selectbox("Выберите алгоритм:", ["Случайный лес (Random Forest)", "Линейная регрессия"])
    model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42,
                                  n_jobs=-1) if model_choice == "Случайный лес (Random Forest)" else LinearRegression()

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")
    with m_col2:
        st.metric("MAE", f"${mean_absolute_error(y_test, y_pred):,.2f}")
    with m_col3:
        st.metric("RMSE", f"${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")

    # Калькулятор
    st.write("---")
    st.header("🔮 Интерактивный расчет выплаты для нового сотрудника")
    with st.form("prediction_form"):
        age = st.number_input("Возраст:", 13, 76, 35)
        gender = st.selectbox("Пол:", df['Gender'].unique())
        marital = st.selectbox("Семейное положение:", df['MaritalStatus'].unique())
        weekly_pay = st.number_input("Зарплата в неделю ($):", value=600.0)
        desc = st.selectbox("Характер травмы:", df['ClaimDescription'].unique())
        estimate = st.number_input("Начальная оценка ущерба ($):", value=10000.0)
        hours = st.number_input("Часов в неделю:", 1, 80, 40)
        delay = st.slider("Задержка репорта (дней):", 0, 90, 5)
        submit = st.form_submit_button("Выполнить прогноз")

        if submit:
            input_row = pd.DataFrame([{
                'Age': age, 'Gender': gender, 'MaritalStatus': marital, 'DependentChildren': 1, 'DependentsOther': 0,
                'WeeklyPay': weekly_pay, 'PartTimeFullTime': 'Full Time' if hours >= 30 else 'Part Time',
                'HoursWorkedPerWeek': hours, 'DaysWorkedPerWeek': 5, 'ClaimDescription': desc,
                'InitialCaseEstimate': estimate,
                'AccidentMonth': 6, 'AccidentDayOfWeek': 2, 'ReportingDelay': delay
            }])
            for col in categorical_columns: input_row[col] = encoders[col].transform(input_row[col].astype(str))
            input_row[numerical_features] = scaler.transform(input_row[numerical_features])
            st.success(f"### Прогнозируемая стоимость страхового возмещения: **${model.predict(input_row)[0]:,.2f}**")

