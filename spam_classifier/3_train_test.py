"""
Train/test split for the bag-of-words spam classifier.
======================================================

Same neuron as 2_bag_of_words.py. Same sigmoid. Same for-loop update.
One change: before any training, hold 2 of the 10 labeled emails out.

Those 2 are the exam. The other 8 are the homework. Weights move only on
the homework. After training stops, the same frozen weights grade both
sets. The homework score says the model fit the rows it studied. The exam
score is the one that stands in for a new email.

80/20 of 10 rows is 8 and 2. The shuffle happens once, under a fixed seed,
and that membership stays put on every run.

Still no libraries. Only the Python standard library.
"""

import math
import random
import re


# label = 1 means SPAM, 0 means NOT spam (ham). Same 10 emails as model 2.
EMAILS = [
    ("WIN a FREE prize now!!! click http://bit.ly/xyz", 1),
    ("Congratulations! You won money, claim your FREE gift!!!", 1),
    ("URGENT: free offer, click here http://spam.link now!!!", 1),
    ("Cheap meds, buy now, limited free trial!!! http://deal.co", 1),
    ("Free money!!! click the link to win big http://win.biz", 1),
    ("Hi Sam, are we still on for lunch tomorrow?", 0),
    ("Please find the quarterly report attached. Thanks.", 0),
    ("Can you review my pull request when you get a chance?", 0),
    ("Reminder: team standup moved to 10am today.", 0),
    ("Thanks for dinner last night, it was great to catch up.", 0),
]

# Seeds 0, 1, and 2 hold out two ham emails. Seed 3 is the first shuffle that
# holds out one spam and one ham, so the two-row exam contains both answers.
# Chosen from the labels alone, then locked. Do not pick a new seed after
# reading the exam score -- that would be choosing the exam to suit the model.
SPLIT_SEED = 3
TEST_FRACTION = 0.2

# Copied from 2_bag_of_words.py. These stay put after the exam is graded.
EPOCHS = 300
LEARNING_RATE = 0.1


def tokenize(text):
    """Lowercase, then pull out 'word' tokens. Same rule as model 2."""
    return re.findall(r"[a-z0-9]+", text.lower())


def hold_out(emails, seed, test_fraction):
    """Shuffle once, then freeze. Return (homework, exam).

    The first slice is the exam. Everything else trains. round(10 * 0.2) is 2,
    which is the 80/20 cut on this list. random.Random(seed) repeats the same
    shuffle every time this file runs.
    """
    rows = list(emails)
    random.Random(seed).shuffle(rows)
    n_exam = int(round(len(rows) * test_fraction))
    exam = rows[:n_exam]
    homework = rows[n_exam:]
    return homework, exam


def build_vocabulary(emails):
    """One slot per word that appears in these emails, and no others.

    Call this on the homework only. A word that shows up solely in the exam
    never gets a weight. extract_features then ignores it.
    """
    counts = {}
    for text, _label in emails:
        for word in tokenize(text):
            counts[word] = counts.get(word, 0) + 1

    vocab = {}
    for word in sorted(counts):
        vocab[word] = len(vocab)
    return vocab


def extract_features(text, vocab):
    """Word counts in vocab order. Words outside vocab stay at 0 -- they are skipped."""
    features = [0.0] * len(vocab)
    for word in tokenize(text):
        idx = vocab.get(word)
        if idx is not None:
            features[idx] += 1.0
    return features


def unseen_words(text, vocab):
    """Words in this email that the homework vocabulary never allocated a weight."""
    return sorted({word for word in tokenize(text) if word not in vocab})


def sigmoid(z):
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def predict_probability(features, weights, bias):
    z = bias
    for x, w in zip(features, weights):
        z += x * w
    return sigmoid(z)


def train(emails, vocab, epochs, learning_rate):
    """Same update as model 2. `emails` must be the homework slice only."""
    weights = [0.0] * len(vocab)
    bias = 0.0
    dataset = [(extract_features(text, vocab), label) for text, label in emails]

    print(f"Vocabulary from the {len(emails)} homework emails: {len(vocab)} weights\n")
    print(f"{'epoch':>6} | {'avg loss':>9}")
    print("-" * 20)

    for epoch in range(epochs):
        total_loss = 0.0
        for features, truth in dataset:
            prediction = predict_probability(features, weights, bias)
            error = prediction - truth
            for i in range(len(weights)):
                weights[i] -= learning_rate * error * features[i]
            bias -= learning_rate * error

            p = min(max(prediction, 1e-12), 1 - 1e-12)
            total_loss += -(truth * math.log(p) + (1 - truth) * math.log(1 - p))

        if epoch < 5 or (epoch + 1) % 50 == 0:
            print(f"{epoch + 1:>6} | {total_loss / len(dataset):>9.4f}")

    return weights, bias


def grade(title, emails, vocab, weights, bias):
    """Compare each frozen guess to the label. Return how many were right.

    This does not update weights. `title` is either the homework or the exam.
    """
    print(f"\n{title}")
    print("-" * 70)
    correct = 0
    for text, truth in emails:
        prob = predict_probability(extract_features(text, vocab), weights, bias)
        verdict = "SPAM" if prob >= 0.5 else "not spam"
        truth_label = "SPAM" if truth == 1 else "not spam"
        hit = verdict == truth_label
        correct += hit
        mark = "OK " if hit else "XX "
        print(f"  {mark} p(spam)={prob:5.2f}  guess={verdict:8}  | {text}")
        missing = unseen_words(text, vocab)
        if missing:
            print(f"       no weight for: {', '.join(missing)}")
    print(f"Score: {correct}/{len(emails)}")
    return correct


def show_split(homework, exam):
    print(f"Fixed split, seed {SPLIT_SEED}. Same 8 and same 2 on every run.\n")
    print(f"Homework ({len(homework)}) -- weights update on these:")
    for text, truth in homework:
        label = "SPAM" if truth == 1 else "ham "
        print(f"  {label}  {text}")
    print(f"\nExam ({len(exam)}) -- held out, graded once at the end:")
    for text, truth in exam:
        label = "SPAM" if truth == 1 else "ham "
        print(f"  {label}  {text}")
    print()


def main():
    print("=" * 70)
    print("Bag-of-words spam classifier, with a fixed holdout")
    print("=" * 70, "\n")

    homework, exam = hold_out(EMAILS, SPLIT_SEED, TEST_FRACTION)
    show_split(homework, exam)

    vocab = build_vocabulary(homework)
    weights, bias = train(homework, vocab, EPOCHS, LEARNING_RATE)

    grade("Homework score (emails the weights were nudged on)", homework, vocab, weights, bias)
    grade("Exam score (emails the weights never saw)", exam, vocab, weights, bias)

    print("\n" + "-" * 70)
    print(f"Held back {TEST_FRACTION:.0%} of the emails as the exam.")
    print(f"Trained on the rest for {EPOCHS} epochs.")
    print("Graded the homework: the emails the weights were trained on.")
    print("Graded the exam: the held-out sample, using those same weights.")


if __name__ == "__main__":
    main()
