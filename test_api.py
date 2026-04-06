# test_api.py
import requests

url = "http://127.0.0.1:5000/predict"

messages = [
    "Win a FREE iPhone now!!!",
    "Hey, are we meeting today?",
    "Congratulations! Claim your prize now!",
    "Call me when you are free"
]

for msg in messages:
    response = requests.post(url, json={"message": msg})

    print("Message:", msg)
    print("Response:", response.json())
    print("-" * 40)