"""
k-nearest neighbors for the spam emails.
=========================================

Same 10 emails as 3_train_test.py. Same holdout: seed 3, 20% exam, 80% homework.
One change: there is no training loop and there are no weights.

The homework emails are the model. To label an email, count how many word
occurrences it shares with each homework email. The K closest vote, and the
majority label wins. An email is not allowed to vote for itself.

Still no libraries. Only the Python standard library.
"""

import random
import re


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

# Same locked split as 3_train_test.py.
SPLIT_SEED = 3
TEST_FRACTION = 0.2

# How many homework emails get a vote. 3 keeps the vote from tying.
K = 3


def tokenize(text):
    """Lowercase, then pull out word tokens. Same rule as model 2."""
    return re.findall(r"[a-z0-9]+", text.lower())


def hold_out(emails, seed, test_fraction):
    """Shuffle once with the seed, then freeze. Return (homework, exam)."""
    rows = list(emails)
    random.Random(seed).shuffle(rows)
    n_exam = int(round(len(rows) * test_fraction))
    return rows[n_exam:], rows[:n_exam]


def build_vocabulary(emails):
    """One slot per word in the homework. Exam-only words never get a slot."""
    counts = {}
    for text, _label in emails:
        for word in tokenize(text):
            counts[word] = counts.get(word, 0) + 1
    vocab = {}
    for word in sorted(counts):
        vocab[word] = len(vocab)
    return vocab


def extract_features(text, vocab):
    """Word counts in vocab order. Words outside vocab stay at 0."""
    features = [0.0] * len(vocab)
    for word in tokenize(text):
        idx = vocab.get(word)
        if idx is not None:
            features[idx] += 1.0
    return features


def shared_count(left, right):
    """How many word occurrences the two count-lists have in common.

    min(2, 1) on the 'free' slot counts as 1 shared 'free'. Bigger means closer.
    """
    return sum(min(a, b) for a, b in zip(left, right))


def shared_words(left_text, right_text, vocab):
    """The homework words both emails actually contain."""
    left = set(tokenize(left_text))
    right = set(tokenize(right_text))
    return sorted(word for word in left & right if word in vocab)


def nearest(query, stored, k, skip_index=None):
    """Return the k stored rows with the most shared words.

    stored rows are (features, label, text). On a tie, the earlier homework
    row wins, so the frozen shuffle also freezes the tie break.
    """
    ranked = []
    for index, (features, label, text) in enumerate(stored):
        if index == skip_index:
            continue
        overlap = shared_count(query, features)
        ranked.append((overlap, index, label, text))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked[:k]


def majority(neighbors):
    """1 if spam has at least as many votes as ham."""
    spam_votes = sum(label for _overlap, _index, label, _text in neighbors)
    return 1 if spam_votes * 2 >= len(neighbors) else 0


def label_name(label):
    return "SPAM" if label == 1 else "ham "


def show_split(homework, exam):
    print(f"Fixed split, seed {SPLIT_SEED}. Same 8 and same 2 as the train/test file.\n")
    print(f"Homework ({len(homework)}) -- these rows are the model:")
    for text, truth in homework:
        print(f"  {label_name(truth)}  {text}")
    print(f"\nExam ({len(exam)}) -- held out:")
    for text, truth in exam:
        print(f"  {label_name(truth)}  {text}")
    print()


def grade(title, emails, stored, vocab, k, skip_self):
    """Vote a label for each email. Return how many votes matched the truth."""
    print(title)
    print("-" * 70)
    correct = 0
    for row_index, (text, truth) in enumerate(emails):
        features = extract_features(text, vocab)
        skip = row_index if skip_self else None
        neighbors = nearest(features, stored, k, skip_index=skip)
        guess = majority(neighbors)
        hit = guess == truth
        correct += hit
        mark = "OK " if hit else "XX "
        votes = ", ".join(label_name(label).strip() for _o, _i, label, _t in neighbors)
        print(f"  {mark} guess={label_name(guess).strip():8}  votes={votes}  | {text}")
        for overlap, _index, label, neighbor_text in neighbors:
            words = ", ".join(shared_words(text, neighbor_text, vocab)) or "(none)"
            print(f"       shared {int(overlap):2}  {label_name(label)}  {words}  | {neighbor_text}")
    print(f"Score: {correct}/{len(emails)}")
    return correct


def main():
    print("=" * 70)
    print(f"k-nearest neighbors (k={K}), same holdout as the train/test file")
    print("=" * 70, "\n")

    homework, exam = hold_out(EMAILS, SPLIT_SEED, TEST_FRACTION)
    show_split(homework, exam)

    vocab = build_vocabulary(homework)
    stored = [
        (extract_features(text, vocab), label, text) for text, label in homework
    ]
    print(f"Stored {len(stored)} homework emails. {len(vocab)} word slots. No weights.\n")

    grade(
        f"Homework score (each email votes with the other {K} closest)",
        homework,
        stored,
        vocab,
        K,
        skip_self=True,
    )
    grade(
        f"Exam score (majority of the {K} closest homework emails)",
        exam,
        stored,
        vocab,
        K,
        skip_self=False,
    )

    print("\n" + "-" * 70)
    print(f"Held back {TEST_FRACTION:.0%} of the emails as the exam.")
    print(f"Stored the other emails. No epochs and no weights. k={K}.")
    print("Graded the homework by the closest other homework emails.")
    print("Graded the exam the same way: majority label of the closest ones.")


if __name__ == "__main__":
    main()
