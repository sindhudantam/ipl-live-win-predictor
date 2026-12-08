
import streamlit as st
import pickle
import pandas as pd

# IPL Teams
teams = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

# IPL Cities
cities = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]

# Load trained ML pipeline
with open('pipe.pkl', 'rb') as file:
    pipe = pickle.load(file)

# Application title
st.title('IPL Win Predictor')
st.write('Predict the winning probability of an IPL team.')

# Select teams
col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox(
        'Select the batting team',
        sorted(teams)
    )

with col2:
    bowling_team = st.selectbox(
        'Select the bowling team',
        sorted(teams)
    )

# Select city
selected_city = st.selectbox(
    'Select host city',
    sorted(cities)
)

# Match target
target = st.number_input(
    'Target',
    min_value=1,
    max_value=500,
    value=180
)

# Match details
col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input(
        'Score',
        min_value=0,
        max_value=500,
        value=100
    )

with col4:
    overs = st.number_input(
        'Overs completed',
        min_value=0.0,
        max_value=20.0,
        value=10.0,
        step=0.1
    )

with col5:
    wickets_out = st.number_input(
        'Wickets out',
        min_value=0,
        max_value=10,
        value=2
    )

# Prediction button
if st.button('Predict Probability'):

    balls_completed = int(overs) * 6 + round((overs % 1) * 10)

    balls_left = 120 - balls_completed
    runs_left = target - score
    wickets_remaining = 10 - wickets_out

    if batting_team == bowling_team:
        st.error('Batting and bowling teams cannot be the same.')

    elif balls_completed > 120:
        st.error('Overs completed cannot exceed 20.')

    elif balls_completed < 0 or balls_left < 0:
        st.error('Invalid overs entered.')

    elif runs_left < 0:
        st.error('Current score cannot exceed the target.')

    elif overs > 0 and balls_completed > 0:
        crr = score / (balls_completed / 6)
        rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

        input_df = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'city': [selected_city],
            'runs_left': [runs_left],
            'balls_left': [balls_left],
            'wickets': [wickets_remaining],
            'total_runs_x': [target],
            'crr': [crr],
            'rrr': [rrr]
        })

        result = pipe.predict_proba(input_df)

        loss = result[0][0]
        win = result[0][1]

        st.subheader('Match Winning Probability')

        st.success(
            f'{batting_team}: {round(win * 100, 2)}%'
        )

        st.info(
            f'{bowling_team}: {round(loss * 100, 2)}%'
        )

    elif balls_completed == 0:
        st.error('Enter at least one completed ball before predicting.')

    else:
        st.error('Please check your match inputs.')
