# Email Spam Detection - small project with a GUI
# Models: Naive Bayes / Logistic Regression
# Metrics: Accuracy, Precision, Recall, F1

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# tiny backup data so the app still works if you don't load a csv
# (load the real dataset for good results!)
backup_spam = [
    "WINNER!! You won a free prize, click here now",
    "Congratulations, claim your $1000 gift card today",
    "Free entry in our weekly draw, text WIN to 80085",
    "URGENT! Your account is locked, verify your password",
    "Get cheap meds online no prescription needed",
    "You have been selected for a cash reward, call now",
    "Limited offer!!! Buy now and get 90% off",
    "Earn money from home, no experience needed",
]
backup_ham = [
    "Hey, are we still meeting at 6 tonight?",
    "Can you send me the report before the meeting",
    "Thanks for the help yesterday, really appreciated it",
    "Mom called, call her back when you can",
    "I'll be late, traffic is terrible",
    "Don't forget to bring the notes for class",
    "Lunch tomorrow? I know a good place",
    "The project deadline moved to Friday",
]

model = None
vectorizer = None
data = None


def make_backup_data():
    texts = backup_spam + backup_ham
    labels = ["spam"] * len(backup_spam) + ["ham"] * len(backup_ham)
    return pd.DataFrame({"label": labels, "text": texts})


def load_csv():
    global data
    path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not path:
        return
    try:
        df = pd.read_csv(path, encoding="latin-1")
        # kaggle spam.csv uses v1 / v2, others use label / text
        if "v1" in df.columns:
            df = df[["v1", "v2"]]
        else:
            df = df.iloc[:, :2]
        df.columns = ["label", "text"]
        df["label"] = df["label"].astype(str).str.lower().str.strip()
        df = df[df["label"].isin(["spam", "ham"])].dropna()
        data = df
        file_label.config(text=f"Loaded: {len(df)} messages")
    except Exception as e:
        messagebox.showerror("Error", f"Couldn't read the file:\n{e}")


def train():
    global model, vectorizer, data
    if data is None:
        data = make_backup_data()
        file_label.config(text="Using small backup data")

    x = data["text"]
    y = (data["label"] == "spam").astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    if algo_box.get() == "Naive Bayes":
        model = MultinomialNB()
    else:
        model = LogisticRegression(max_iter=1000)
    model.fit(x_train_vec, y_train)

    pred = model.predict(x_test_vec)
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)

    result_text.config(
        text=f"Accuracy:  {acc:.3f}\nPrecision: {prec:.3f}\n"
             f"Recall:    {rec:.3f}\nF1-score:  {f1:.3f}"
    )


def check_message():
    if model is None:
        messagebox.showinfo("Wait", "Train the model first.")
        return
    msg = input_box.get("1.0", tk.END).strip()
    if not msg:
        messagebox.showinfo("Empty", "Type a message first.")
        return
    vec = vectorizer.transform([msg])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][pred]
    if pred == 1:
        answer.config(text=f"SPAM  ({prob:.0%} sure)", foreground="red")
    else:
        answer.config(text=f"HAM - looks normal  ({prob:.0%} sure)", foreground="green")


# ---------- window ----------
root = tk.Tk()
root.title("Email Spam Detector")
root.geometry("520x560")

ttk.Label(root, text="Email Spam Detector", font=("Arial", 16, "bold")).pack(pady=10)

top = ttk.Frame(root)
top.pack(pady=5)
ttk.Button(top, text="Load CSV", command=load_csv).grid(row=0, column=0, padx=5)
algo_box = ttk.Combobox(top, values=["Naive Bayes", "Logistic Regression"],
                        state="readonly", width=20)
algo_box.current(0)
algo_box.grid(row=0, column=1, padx=5)
ttk.Button(top, text="Train", command=train).grid(row=0, column=2, padx=5)

file_label = ttk.Label(root, text="No file loaded")
file_label.pack()

result_text = ttk.Label(root, text="(metrics will show here)", font=("Courier", 11))
result_text.pack(pady=10)

ttk.Label(root, text="Type or paste a message:").pack()
input_box = tk.Text(root, height=8, width=55)
input_box.pack(pady=5)

ttk.Button(root, text="Check message", command=check_message).pack(pady=8)
answer = ttk.Label(root, text="", font=("Arial", 14, "bold"))
answer.pack(pady=10)

root.mainloop()
