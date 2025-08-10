# user interface

import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("data.csv")

df['climate'] = df['climate'].str.strip().str.lower()


# user input

# user type
user_type = input("Are you a new or existing customer? (new/existing): ").strip().lower()

# existing
if user_type == "existing":
    user_id = int(input("Enter your user ID: "))
    user_history = df[df['user_id'] == user_id]

    if user_history.empty:
        print("User ID not found.")
        exit()

    
    user_profile = user_history[['age', 'budget', 'activity_level', 'trip_length']].mean()
    user_profile['climate'] = user_history['climate'].mode()[0]
    visited = set(user_history['preferred_destination'])
    candidates = df[~df['preferred_destination'].isin(visited)]

# new user
else:  
    def normalize_climate(c): return c.strip().lower()
    def normalize_activity(a): return int(a.strip())

    age = int(input("What is your age? "))
    activity_level = normalize_activity(input("Preferred activity level (0 for relaxing - 4 adventure): "))
    budget = int(input("What is your trip budget in USD? ($1800+): "))
    trip_length = int(input("How long will the trip be (1-15 days)? "))
    climate = normalize_climate(input("Preferred climate (cold, mediterranean, tropical, temperate): "))

    user_profile = {
        'age': age,
        'budget': budget,
        'activity_level': activity_level,
        'trip_length': trip_length,
        'climate': climate
    }

    candidates = df.copy()


user_df = pd.DataFrame([user_profile])
combined = pd.concat([candidates[['age', 'budget', 'activity_level', 'trip_length', 'climate']], user_df], ignore_index=True)
combined = pd.get_dummies(combined, columns=['climate'])

# normalize
scaler = StandardScaler()
scaled = scaler.fit_transform(combined)
user_scaled = scaled[-1:]
data_scaled = scaled[:-1]
distances = euclidean_distances(user_scaled, data_scaled)[0]

candidates = candidates.copy()
candidates['distance'] = distances
recommendations = candidates.nsmallest(3, 'distance')

# explain 
def explain_similarity(row, user_row):
    features = ['age', 'budget', 'activity_level', 'trip_length']
    diffs = {feat: abs(row[feat] - user_row[feat]) for feat in features}
    closest = sorted(diffs.items(), key=lambda x: x[1])[:2]  
    explanations = [f"{k.replace('_', ' ')} match" for k, v in closest]
    return " and ".join(explanations)

# display
print("\nTop 3 recommended destinations for you:\n")
for idx, row in recommendations.iterrows():
    reason = explain_similarity(row, user_df.iloc[0])
    print(f"{row['preferred_destination']} — Climate: {row['climate'].capitalize()}, "
          f"Trip Length: {row['trip_length']} days, Budget: ${row['budget']}, Activity: {row['activity_level']}")
    print(f" Why this was recommended: Closest match in {reason}.\n")



