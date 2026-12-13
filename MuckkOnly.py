
import requests
import pandas as pd
import json
import time
import os

APP_ID = 1625450  # Muck API game 
TARGET_REVIEWS = 2000

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"

PROGRESS_FILE = "steam_muck_progress.csv"
CHECKPOINT_FILE = "steam_muck_checkpoint.json"
OUTPUT_FILE = "steam_muck_review.csv"


reviews_data = []
review_ids = set()
cursor = "*"

if os.path.exists(PROGRESS_FILE):
    old_df = pd.read_csv(PROGRESS_FILE)

    for _, row in old_df.iterrows():
        review_id = str(row["recommendationid"])

        if review_id not in review_ids:
            review_ids.add(review_id)

            reviews_data.append({
                "recommendationid": review_id,
                "review": row["review"],
                "voted_up": bool(row["voted_up"])
            })

    print("Previous progress loaded:", len(reviews_data))

if os.path.exists(CHECKPOINT_FILE):
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    cursor = checkpoint.get("cursor", "*")

print("Starting Steam review collection...")
print("Target:", TARGET_REVIEWS)
print("Already collected:", len(reviews_data))
print()


# Save progress
def save_progress(next_cursor):

    progress_df = pd.DataFrame(
        reviews_data,
        columns=["recommendationid", "review", "voted_up"]
    )

    progress_df.to_csv(
        PROGRESS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump({"cursor": next_cursor}, file)



#Collect the reviews
session = requests.Session()

while len(reviews_data) < TARGET_REVIEWS:

    input_data = {
        "appid": APP_ID,
        "filter": 1,
        "languages": ["english"],
        "review_type": 0,
        "purchase_type": 1,
        "num_per_page": 100,
        "cursor": cursor
    }

    params = {
        "input_json": json.dumps(input_data)
    }

    response = None

    # In case steam request already met the quota limit
    for attempt in range(8):

        try:
            response = session.get(
                URL,
                params=params,
                timeout=30
            )

        except requests.RequestException as error:
            print("Connection error:", error)
            wait_time = min(30 * (2 ** attempt), 300)
            print("Waiting", wait_time, "seconds...")
            time.sleep(wait_time)
            continue

        if response.status_code == 200:
            break

        if response.status_code == 429 or response.status_code >= 500:
            wait_time = min(30 * (2 ** attempt), 300)

            print("Request failed:", response.status_code)
            print("Waiting", wait_time, "seconds before retry...")

            time.sleep(wait_time)
            continue

        print("Unexpected HTTP error:", response.status_code)
        print(response.text[:500])
        break

    else:
        print("Maximum retry attempts reached.")
        print("Progress has been saved.")
        break

    if response is None or response.status_code != 200:
        print("Stopping collection.")
        break


# check the response
    try:
        data = response.json()
        result = data.get("response", {})
    except ValueError:
        print("Steam returned an invalid JSON response.")
        break

    reviews = result.get("reviews", [])

    if not reviews:
        print("No more reviews available.")
        break

# Process for each review
    for item in reviews:

        review_text = item.get("review", "").strip()
        review_id = item.get("recommendationid")
        voted_up = item.get("voted_up")

        if not review_text:
            continue

        if review_id is None or voted_up is None:
            continue

        review_id = str(review_id)

        if review_id in review_ids:
            continue

        review_ids.add(review_id)

        reviews_data.append({
            "recommendationid": review_id,
            "review": review_text,
            "voted_up": voted_up
        })

        if len(reviews_data) >= TARGET_REVIEWS:
            break


# In case the cursor didnt change, it will stop to avoid infinite loop
    next_cursor = result.get("cursor")

    if not next_cursor or next_cursor == cursor:
        print("No new cursor available.")
        save_progress(cursor)
        break

    cursor = next_cursor
    save_progress(cursor)

    print(
        "Collected:",
        len(reviews_data),
        "/",
        TARGET_REVIEWS
    )

    time.sleep(2)


# Save the Data into CSV file
save_progress(cursor)

df = pd.DataFrame(reviews_data)

# We only need review and voted up
df = df[["review", "voted_up"]]

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print()
print("==========================================")
print("COLLECTION FINISHED")
print("==========================================")

print("Total reviews:", len(df))
print("Saved file:", OUTPUT_FILE)
print("Columns:", df.columns.tolist())

print()
print("Target distribution:")
print(df["voted_up"].value_counts())

print()
print("Percentage distribution:")
print(df["voted_up"].value_counts(normalize=True) * 100)
