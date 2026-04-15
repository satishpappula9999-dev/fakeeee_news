# download_datasets.py
# downloads WELFake + ISOT + FakeNewsNet from kaggle and merges them
import kagglehub, pandas as pd, os

print("Downloading WELFake...")
path = kagglehub.dataset_download("saurabhshahane/fake-news-classification")
wf = pd.read_csv(os.path.join(path, "WELFake_Dataset.csv"))
wf = wf[["text", "label"]].dropna()
wf["source"] = "welfake"
print(f"  WELFake: {len(wf)} rows")

print("Downloading ISOT...")
path2 = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
true_df = pd.read_csv(os.path.join(path2, "True.csv"))
fake_df = pd.read_csv(os.path.join(path2, "Fake.csv"))
true_df["label"] = 0
fake_df["label"] = 1
isot = pd.concat([true_df, fake_df])[["text", "label"]].dropna()
isot["source"] = "isot"
print(f"  ISOT: {len(isot)} rows")

print("Downloading FakeNewsNet...")
path3 = kagglehub.dataset_download("algord/fake-news")
fnn = pd.read_csv(os.path.join(path3, "FakeNewsNet.csv"))
fnn = fnn.rename(columns={"real": "label", "title": "text"})[["text", "label"]].dropna()
fnn["label"] = (1 - fnn["label"]).astype(int)
fnn["source"] = "fakenewsnet"
print(f"  FakeNewsNet: {len(fnn)} rows")

combined = pd.concat([wf, isot, fnn], ignore_index=True)
combined["text"] = combined["text"].astype(str)
combined = combined[combined["text"].str.len() >= 50]
combined = combined.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
print(f"\nCombined: {len(combined)} articles")
print(f"Labels: {combined['label'].value_counts().to_dict()}")

os.makedirs("app/data", exist_ok=True)
combined.to_csv("app/data/combined_dataset.csv", index=False)
print("Saved to app/data/combined_dataset.csv")
