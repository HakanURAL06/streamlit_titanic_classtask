import streamlit as st
import pandas as pd

st.set_page_config(page_title="Titanic Passenger Insights", layout="wide")

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

cols = ['survived', 'pclass', 'sex', 'age', 'fare', 'embarked']
df_clean = df.loc[:, cols].copy()

miss_before = df_clean[['age', 'embarked']].isnull().sum()
df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())
df_clean['embarked'] = df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])
miss_after = df_clean[['age', 'embarked']].isnull().sum()

bins = [0, 12, 18, 35, 60, 120]
labels = ['Child', 'Teen', 'Young Adult', 'Adult', 'Older Adult']
df_clean['age_group'] = pd.cut(df_clean['age'], bins=bins, labels=labels, include_lowest=True)

df_trans = df_clean.copy()
df_trans['age_norm'] = (df_trans['age'] - df_trans['age'].min()) / (df_trans['age'].max() - df_trans['age'].min())
df_trans['fare_norm'] = (df_trans['fare'] - df_trans['fare'].min()) / (df_trans['fare'].max() - df_trans['fare'].min())
df_trans = pd.get_dummies(df_trans, columns=['sex', 'embarked'], dtype=int)

st.sidebar.header("Filters")
pclass_opt = st.sidebar.selectbox("Passenger Class", ["All", 1, 2, 3])
sex_opt = st.sidebar.selectbox("Sex", ["All", "male", "female"])
age_opt = st.sidebar.selectbox("Age Group", ["All", "Child", "Teen", "Young Adult", "Adult", "Older Adult"])

st.sidebar.write("---")
st.sidebar.caption("Prepared by: Hakan Ural (0515240030)")
st.sidebar.caption("Course: Programming for Data Science")

filtered_df = df_clean.copy()
if pclass_opt != "All":
    filtered_df = filtered_df[filtered_df['pclass'] == pclass_opt]
if sex_opt != "All":
    filtered_df = filtered_df[filtered_df['sex'] == sex_opt]
if age_opt != "All":
    filtered_df = filtered_df[filtered_df['age_group'] == age_opt]

st.title("Titanic Passenger Insights")
st.write("Explore survival patterns across passenger groups")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Explore", "Preprocessing", "Data Explorer"])

with tab1:
    total = len(filtered_df)
    surv = int(filtered_df['survived'].sum())
    rate = (surv / total * 100) if total > 0 else 0
    avg_fare = filtered_df['fare'].mean() if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passengers", total)
    c2.metric("Survivors", surv)
    c3.metric("Survival Rate", f"{rate:.1f}%")
    c4.metric("Average Fare", f"{avg_fare:.2f}")

    st.write("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Survival Counts")
        surv_counts = filtered_df['survived'].value_counts()
        st.bar_chart(surv_counts, color="#1f4e78")
    with col2:
        st.subheader("Survival Rate by Class")
        class_rate = filtered_df.groupby('pclass')['survived'].mean()
        st.bar_chart(class_rate, color="#008080")
    
    st.caption("Note: Rates describe this dataset only.")

with tab2:
    st.subheader("Compare Passenger Groups")
    g1, g2 = st.columns(2)
    with g1:
        st.write("Survival Rate by Class")
        st.bar_chart(filtered_df.groupby('pclass')['survived'].mean(), color="#1f4e78")
    with g2:
        st.write("Survival Rate by Sex")
        st.bar_chart(filtered_df.groupby('sex')['survived'].mean(), color="#008080")

    g3, g4 = st.columns(2)
    with g3:
        st.write("Age Group Counts")
        st.bar_chart(filtered_df['age_group'].value_counts(), color="#1f4e78")
    with g4:
        st.write("Average Fare by Class")
        st.bar_chart(filtered_df.groupby('pclass')['fare'].mean(), color="#008080")

    st.write("Finding: Female passengers and 1st class passengers have higher survival rates in this dataset.")

with tab3:
    st.subheader("Dataset Info")
    st.write("Shape:", df.shape)
    st.write("Data Types:")
    st.write(df.dtypes.astype(str))
    st.write("First 5 rows:")
    st.dataframe(df.head())

    st.subheader("1. Missing Values")
    st.write("Age filled with median, embarked filled with mode.")
    miss_df = pd.DataFrame({"Before": miss_before, "After": miss_after})
    st.table(miss_df)

    st.subheader("2. Min-Max Normalization")
    st.write("Age and fare scaled between 0 and 1.")
    st.dataframe(df_trans[['age', 'age_norm', 'fare', 'fare_norm']].head(5))

    st.subheader("3. Age Discretization")
    st.write("Age values grouped into 5 categories.")
    st.dataframe(df_clean[['age', 'age_group']].head(5))

    st.subheader("4. Dummy Coding")
    st.write("Sex and embarked converted to dummy variables.")
    c_before, c_after = st.columns(2)
    with c_before:
        st.write("Before")
        st.dataframe(df_clean[['sex', 'embarked']].head(5))
    with c_after:
        st.write("After")
        dummy_cols = [c for c in df_trans.columns if 'sex_' in c or 'embarked_' in c]
        st.dataframe(df_trans[dummy_cols].head(5))

with tab4:
    st.subheader("Data Explorer")
    view = st.radio("Select view", ["Raw", "Cleaned", "Transformed"], horizontal=True)
    
    if view == "Raw":
        data_show = df.loc[filtered_df.index]
    elif view == "Cleaned":
        data_show = filtered_df
    else:
        data_show = df_trans.loc[filtered_df.index]

    selected_cols = st.multiselect("Choose columns", list(data_show.columns), default=list(data_show.columns)[:6])
    st.write("Row count:", len(data_show))
    if selected_cols:
        st.dataframe(data_show[selected_cols])

st.write("---")
st.caption("Created by Hakan Ural (0515240030) for the Programming for Data Science course.") 