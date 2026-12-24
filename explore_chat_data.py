# explore_chat_data.py
# Week 12 Part II: Apply Week 6 skills to the Chat Manager data

import pandas as pd

df1 = pd.read_csv('data/training_sessions.csv')
df2 = pd.read_csv('data/student_sessions.csv')

print("Training sessions shape:", df1.shape)
print("Student sessions shape:", df2.shape)

print("\nFirst 5 training sessions:")
print(df1.head())

print("\nTag counts (training file):")
print(df1['topics'].value_counts())